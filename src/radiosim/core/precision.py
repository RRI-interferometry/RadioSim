# radiosim/core/precision.py
"""Precision configuration for RadioSim simulations.

The phase path -- baseline vectors, source-position storage and conversion,
direction cosines, the phase argument and the phasor -- is ``float64`` /
``complex128`` under every configuration and has no precision key.  The keys
here set what is dispatched: compute (``default``), Jones-chain and visibility
accumulation, output, and sky-model storage of flux, spectral index and HEALPix
maps.

Supported precision levels:
- float32/complex64: Single precision (~7 decimal digits)
- float64/complex128: Double precision (~15 decimal digits) - DEFAULT
- float128/complex256: Extended precision (~34 digits) - NumPy only, slow

Presets are named by content:

- ``single``: float32 everywhere except the float64 phase path
- ``mixed``: float64 phase path and accumulation, float32 elsewhere
- ``double``: float64 everywhere, HEALPix map storage included
- ``extended``: float128 where available

The removed names ``fast``, ``standard``, ``precise`` and ``ultra`` are rejected
with the replacement named.

Examples
--------
>>> from radiosim.core.precision import PrecisionConfig
>>> precision = PrecisionConfig.double()
>>> precision = PrecisionConfig.mixed()
>>> precision = PrecisionConfig(default="float64", output="float32")

In Simulator (illustrative; each call needs a configuration document on
disk):

.. code-block:: python

    from radiosim import Simulator
    from radiosim.io import SimulationOverrides

    sim = Simulator.from_yaml(
        "config.yaml",
        overrides=SimulationOverrides(
            backend="jax", jax_device="cpu", precision="mixed"
        ),
    )
    sim = Simulator.from_yaml(
        "config.yaml",
        overrides=SimulationOverrides(
            backend="numpy", precision=PrecisionConfig.extended()
        ),
    )

A backend rejects a precision it cannot honor: ``float128`` is unavailable on
some platforms, and the JAX backend supports ``float32``/``float64`` only.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from fractions import Fraction
from functools import cache
from typing import TYPE_CHECKING, Any, Final, Literal, LiteralString, cast, get_args

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic._internal._model_construction import ModelMetaclass
from pydantic_core import InitErrorDetails, PydanticCustomError
from pydantic_core.core_schema import ErrorType

# =============================================================================
# Precision Level Type
# =============================================================================

PrecisionLevel = Literal["float32", "float64", "float128"]

# Valid precision strings for validation
VALID_PRECISIONS = {"float32", "float64", "float128"}


# =============================================================================
# Platform-specific dtype detection
# =============================================================================


def _check_float128_support() -> bool:
    """Check if float128 is available on this platform."""
    try:
        # Try to create a float128 array
        arr = np.array([1.0], dtype=np.float128)
        # Verify it's actually extended precision, not just an alias
        return arr.dtype.itemsize > 8
    except (TypeError, AttributeError):
        return False


def _check_complex256_support() -> bool:
    """Check if complex256 is available on this platform."""
    try:
        arr = np.array([1.0 + 1.0j], dtype=np.complex256)
        return arr.dtype.itemsize > 16
    except (TypeError, AttributeError):
        return False


# Platform capabilities (evaluated once at import)
FLOAT128_AVAILABLE = _check_float128_support()
COMPLEX256_AVAILABLE = _check_complex256_support()


# =============================================================================
# Dtype Mapping
# =============================================================================


def get_real_dtype(precision: PrecisionLevel, backend: str = "numpy") -> Any:
    """Get the real (non-complex) dtype for a precision level.

    Parameters
    ----------
    precision : str
        Precision level: "float32", "float64", or "float128"
    backend : str
        Backend name for compatibility checking

    Returns
    -------
    dtype
        NumPy or backend-specific dtype

    Raises
    ------
    ValueError
        If precision level is not supported on this backend
    """
    if precision == "float32":
        return np.float32
    elif precision == "float64":
        return np.float64
    elif precision == "float128":
        if backend in ("jax", "dask"):
            warnings.warn(
                f"float128 not supported on {backend} backend. "
                "Falling back to float64.",
                UserWarning,
                stacklevel=2,
            )
            return np.float64
        if not FLOAT128_AVAILABLE:
            warnings.warn(
                "float128 not available on this platform. Falling back to float64.",
                UserWarning,
                stacklevel=2,
            )
            return np.float64
        return np.float128
    else:
        raise ValueError(f"Unknown precision level: {precision}")


def get_complex_dtype(precision: PrecisionLevel, backend: str = "numpy") -> Any:
    """Get the complex dtype for a precision level.

    Parameters
    ----------
    precision : str
        Precision level: "float32", "float64", or "float128"
    backend : str
        Backend name for compatibility checking

    Returns
    -------
    dtype
        NumPy or backend-specific complex dtype
    """
    if precision == "float32":
        return np.complex64
    elif precision == "float64":
        return np.complex128
    elif precision == "float128":
        if backend in ("jax", "dask"):
            warnings.warn(
                f"complex256 not supported on {backend} backend. "
                "Falling back to complex128.",
                UserWarning,
                stacklevel=2,
            )
            return np.complex128
        if not COMPLEX256_AVAILABLE:
            warnings.warn(
                "complex256 not available on this platform. "
                "Falling back to complex128.",
                UserWarning,
                stacklevel=2,
            )
            return np.complex128
        return np.complex256
    else:
        raise ValueError(f"Unknown precision level: {precision}")


def get_dtype_size(precision: PrecisionLevel, complex_type: bool = False) -> int:
    """Get the size in bytes for a precision level.

    Parameters
    ----------
    precision : str
        Precision level
    complex_type : bool
        If True, return size for complex type

    Returns
    -------
    int
        Size in bytes
    """
    sizes = {
        "float32": (4, 8),  # real, complex
        "float64": (8, 16),
        "float128": (16, 32),
    }
    return sizes[precision][1 if complex_type else 0]


# =============================================================================
# Fixed phase-path precision
# =============================================================================

#: The phase path is ``float64`` under every preset, fixed in code: baseline
#: vectors, source-position storage and the solver's conversion of it,
#: direction cosines, the phase argument and the phasor (``complex128``).
#: There is no precision key for it.
PHASE_PATH_REAL_DTYPE: Final = np.float64
PHASE_PATH_COMPLEX_DTYPE: Final = np.complex128


# =============================================================================
# Exact constants at the working precision
# =============================================================================


def prefactor_dtype(dtype: Any) -> np.dtype:
    """Return the dtype a scalar prefactor is formed in for values of ``dtype``.

    Prefactors (unit and brightness factors, frequency ratios, logarithms of
    frequencies) have always been formed in ``float64``; values stored wider
    (the ``extended`` preset's ``long double`` where it is wider than
    ``float64``) take them at their own width, so the factor does not round the
    values to ``float64``. Narrower values keep ``float64`` prefactors, which
    keeps the ``single``, ``mixed`` and ``double`` arithmetic as it was.
    """
    resolved = np.dtype(dtype)
    if resolved.kind != "f":
        raise TypeError(f"prefactor_dtype needs a real float dtype, got {resolved}.")
    return np.dtype(np.result_type(np.float64, resolved))


def exact_fraction(value: Any) -> Fraction:
    """Return the exact rational value of a finite float (any width).

    ``value`` may be a Python float, a NumPy floating scalar or a 0-d array; a
    ``long double`` is read through its own ``as_integer_ratio``, never through
    ``float64``.
    """
    scalar = np.asarray(value)[()]
    if not isinstance(scalar, np.floating | float):
        scalar = np.float64(scalar)
    if not np.isfinite(scalar):
        raise ValueError(f"exact_fraction needs a finite value, got {value!r}.")
    numerator, denominator = scalar.as_integer_ratio()
    return Fraction(numerator, denominator)


def round_fraction(value: Fraction, dtype: Any) -> np.floating[Any]:
    """Round an exact rational once, to nearest even, to the float ``dtype``.

    The result is the correctly rounded ``dtype`` value of ``value`` for every
    binary float NumPy has (``float16`` to a quad ``long double``), formed in
    integer arithmetic so no intermediate ``float64`` is involved. Values whose
    result would be subnormal, zero by underflow, or overflow are refused.
    """
    resolved = np.dtype(dtype)
    if resolved.kind != "f":
        raise TypeError(f"round_fraction needs a real float dtype, got {resolved}.")
    scalar_type = resolved.type
    if value == 0:
        return scalar_type(0)
    info = np.finfo(resolved)
    precision = int(info.nmant) + 1
    negative = value < 0
    numerator = abs(value.numerator)
    denominator = value.denominator
    # Choose ``shift`` so that 2**(precision-1) <= value * 2**shift < 2**precision.
    shift = precision - 1 - (numerator.bit_length() - denominator.bit_length())
    while True:
        if shift >= 0:
            quotient, remainder = divmod(numerator << shift, denominator)
            divisor = denominator
        else:
            divisor = denominator << -shift
            quotient, remainder = divmod(numerator, divisor)
        if quotient >= 1 << precision:
            shift -= 1
        elif quotient < 1 << (precision - 1):
            shift += 1
        else:
            break
    twice = 2 * remainder
    if twice > divisor or (twice == divisor and quotient & 1):
        quotient += 1
    exponent = quotient.bit_length() - 1 - shift
    if exponent < int(info.minexp) or exponent > int(info.maxexp) - 1:
        raise ValueError(
            f"round_fraction: {float(value)!r} is outside the normal range of "
            f"{resolved}."
        )
    # Assemble the integer significand a few bits at a time (at most 32, and
    # fewer than the format's own significand, so each chunk and the chunk
    # radix are exact in ``dtype`` and in float64): every partial value is a
    # prefix of ``quotient`` and fits in ``precision`` bits, so each step is
    # exact, and so is the power-of-two scaling.
    chunk_bits = min(32, int(info.nmant))
    mask = (1 << chunk_bits) - 1
    chunks: list[int] = []
    remaining = quotient
    while remaining:
        chunks.append(remaining & mask)
        remaining >>= chunk_bits
    radix = scalar_type(1 << chunk_bits)
    significand = scalar_type(0)
    for chunk in reversed(chunks):
        significand = significand * radix + scalar_type(chunk)
    result = np.ldexp(significand, -shift)
    return scalar_type(-result if negative else result)


# =============================================================================
# Real powers at the working precision
# =============================================================================

#: ``ln 2`` to 60 decimals, more than any NumPy float holds.
_LN2: Final = Fraction("0.693147180559945309417232121458176568075500134360255254120680")


@cache
def numpy_power_keeps_width() -> bool:
    """Whether NumPy's real ``power`` is accurate at ``long double`` here.

    NumPy's macOS builds do not call the C library's ``powl``: they evaluate a
    ``long double`` power as ``pow`` of the operands rounded to ``float64``
    (``NPY_BLOCK_POWL`` in NumPy's ``npy_config.h``), so on Intel macOS, where
    ``long double`` holds 64 significant bits, the result has only 53. This is
    measured, once per process, on cubes whose exact values are rational, not
    read from the platform's name. Where ``long double`` is ``float64`` there
    is no width to lose and the answer is ``True``.
    """
    info = np.finfo(np.longdouble)
    if int(info.nmant) <= int(np.finfo(np.float64).nmant):
        return True
    bases = np.arange(4, 20, dtype=np.longdouble) / np.longdouble(3)
    cubes = bases ** np.longdouble(3)
    # 4 units in the last place: every sound ``powl`` is well inside it, and a
    # float64 result is some 2**10 of them away.
    tolerance = Fraction(4, 2 ** int(info.nmant))
    return all(
        abs(exact_fraction(cube) / exact_fraction(base) ** 3 - 1) <= tolerance
        for base, cube in zip(bases, cubes, strict=True)
    )


def _is_wide(value: Any) -> bool:
    if not isinstance(value, np.ndarray | np.generic):
        return False
    dtype = np.dtype(cast("Any", value).dtype)
    return dtype.kind == "f" and prefactor_dtype(dtype) != np.float64


def real_power(base: Any, exponent: Any) -> Any:
    """Return ``base ** exponent`` at the operands' own width.

    This is the ``**`` operator, unchanged, for every operand of ``float64`` or
    less, for arrays that are not NumPy's, and wherever NumPy's ``long double``
    power keeps its width (:func:`numpy_power_keeps_width`). Only where NumPy
    would round a wider power to ``float64`` is it evaluated here instead. Use it
    for every real power whose operands can be ``float128`` (the ``extended``
    preset).

    One whole exponent of at most 64 in size is formed by repeated squaring, and
    an exponent of 0.5 by the square root, each within one rounding. Any other
    exponent, an array of exponents, and a base of extreme size take ``exp(t)``,
    ``t = exponent * ln(base)``, with ``t`` carried as an unevaluated sum of two
    values. The path is chosen for the whole array of bases: one base that is
    extreme, infinite, NaN or zero (or negative, for 0.5) sends every element
    through ``exp(t)``, so the last place of the other elements can depend on
    which values share an array with them. Every step is basic arithmetic or a
    square root, so the bits do not depend on the C library.

    Accuracy of ``exp(t)``, measured on x86-64 Linux against a 300-bit
    evaluation and not proven: for ``|t| <= 20`` the largest error found is 1.03
    units of ``2**-64`` (one rounding costs up to 1), over 11 million operands:
    random ones, ones at the steps of the evaluation, and the ranges of
    RadioSim's spectra and beams, each refined by a search for a larger error.
    Beyond that the error grows roughly in proportion to ``|t|``. Two limits
    follow: neighbouring operands can give results one last place out of order,
    and results in the subnormal range can be off by several of the smallest
    subnormal. Special values (zeros, infinities, NaN, a negative base) give the
    IEEE 754 answers and NumPy's warnings.
    """
    if not (_is_wide(base) or _is_wide(exponent)) or numpy_power_keeps_width():
        return base**exponent
    dtype = np.result_type(base, exponent)
    if dtype.kind != "f":
        return base**exponent
    return _wide_power(np.asarray(base, dtype=dtype), np.asarray(exponent, dtype=dtype))


def _two_sum(a: Any, b: Any) -> tuple[Any, Any]:
    """Return ``a + b`` rounded, and its rounding error (Knuth)."""
    total = a + b
    shadow = total - a
    return total, (a - (total - shadow)) + (b - shadow)


def _two_product(a: Any, b: Any, splitter: Any) -> tuple[Any, Any]:
    """Return ``a * b`` rounded, and its rounding error (Dekker)."""
    product = a * b
    scaled = splitter * a
    a_high = scaled - (scaled - a)
    a_low = a - a_high
    scaled = splitter * b
    b_high = scaled - (scaled - b)
    b_low = b - b_high
    error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + (
        a_low * b_low
    )
    return product, error


def _split_ln2(dtype: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``ln 2`` as a short part, exact times an exponent, and the rest."""
    shift = 2 ** (int(np.finfo(dtype).nmant) - 15)
    high = Fraction(int(_LN2 * shift), shift)
    return round_fraction(high, dtype), round_fraction(_LN2 - high, dtype)


def _wide_log(x: np.ndarray, splitter: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return ``ln(x)`` of positive finite ``x`` as an unevaluated sum of two."""
    dtype = x.dtype
    digits = int(np.finfo(dtype).nmant) + 1
    one = dtype.type(1)
    two = dtype.type(2)
    three_halves = dtype.type(1.5)
    mantissa, exponent = np.frexp(x)
    # x = m 2**e with m in [sqrt(1/2), sqrt(2)), so ln(m) never cancels e ln(2).
    low = mantissa < np.sqrt(one / two)
    mantissa = np.where(low, two * mantissa, mantissa)
    power = (exponent - low).astype(dtype)
    # ln(m) = 2 atanh(s), s = (m - 1)/(m + 1). The terms 2 s and 2 s**3 / 3
    # carry their rounding errors; the rest, below 2**-12 of the sum, does not.
    numerator = mantissa - one
    denominator, denominator_error = _two_sum(mantissa, one)
    s = numerator / denominator
    product, product_error = _two_product(s, denominator, splitter)
    s_error = (
        (numerator - product) - product_error - s * denominator_error
    ) / denominator
    square, square_error = _two_product(s, s, splitter)
    cube, cube_error = _two_product(s, square, splitter)
    cube_error = cube_error + s * square_error + dtype.type(3) * square * s_error
    third = cube / three_halves
    product, product_error = _two_product(third, three_halves, splitter)
    third_error = ((cube - product) - product_error + cube_error) / three_halves
    series = np.zeros_like(s)
    # s**2 < 2**-5, so digits/5 + 2 terms leave less than the last place.
    for k in range(digits // 5 + 2, 1, -1):
        series = (series + two / dtype.type(2 * k + 1)) * square
    ln2_high, ln2_low = _split_ln2(dtype)
    high, error = _two_sum(power * ln2_high, two * s)
    high, third_shift = _two_sum(high, third)
    error = error + third_shift
    error = error + (
        power * ln2_low + (two * s_error + (third_error + s * square * series))
    )
    return _two_sum(high, error)


def _wide_exp(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Return ``exp(high + low)``, rounded nearly once."""
    dtype = high.dtype
    info = np.finfo(dtype)
    one = dtype.type(1)
    # Past this the result is 0 or infinite for every format's range.
    limit = dtype.type(2 * int(info.maxexp))
    inside = np.abs(high) < limit
    high = np.clip(high, -limit, limit)
    low = np.where(inside, low, dtype.type(0))
    ln2_high, ln2_low = _split_ln2(dtype)
    power = np.rint(high / (ln2_high + ln2_low))
    # high - power ln2_high is exact, and the remainder is at most ln(2)/2.
    r, r_error = _two_sum(high - power * ln2_high, low - power * ln2_low)
    # exp(r) = 1 + r + r**2/2 (1 + r/3 (1 + r/4 (...))), summed small to large.
    nested = np.ones_like(r)
    for k in range(int(info.nmant) // 4 + 5, 2, -1):
        nested = one + nested * r / dtype.type(k)
    leading, error = _two_sum(np.ones_like(r), r)
    fraction = leading + (error + (r_error * (one + r) + nested * r * r / 2))
    return np.ldexp(fraction, power.astype(np.intc))


#: The largest whole exponent formed by squaring (Zernike terms reach 32).
_LARGEST_SQUARED_POWER: Final = 64


def _pair_product(
    a: tuple[Any, Any], b: tuple[Any, Any], splitter: Any
) -> tuple[Any, Any]:
    """Return the product of two unevaluated sums as an unevaluated sum."""
    product, error = _two_product(a[0], b[0], splitter)
    return _two_sum(product, error + (a[0] * b[1] + a[1] * b[0]))


def _single_exponent_power(base: np.ndarray, exponent: Any, splitter: Any) -> Any:
    """Return ``base ** exponent`` for a small whole exponent or 0.5, or ``None``.

    Every result is rounded once: the products carry their rounding errors, so
    all but the last addition is good to about twice the width. ``None`` sends
    the call to the general evaluation: another exponent, or operands (special
    values, extreme sizes) for which the carried errors would not be exact.
    """
    dtype = base.dtype
    one = dtype.type(1)
    if exponent == dtype.type(0.5):
        # A power takes -0 and -inf to +0 and +inf, a square root does not.
        return None if np.any(np.signbit(base)) else np.sqrt(base)
    if not abs(exponent) <= _LARGEST_SQUARED_POWER or np.rint(exponent) != exponent:
        return None
    count = int(exponent)
    if count == 0:
        return np.ones_like(base)
    if count == 1:
        return base.copy()
    if count == 2:
        return base * base
    if count == -1:
        return one / base
    if not np.all(np.isfinite(base)) or np.any(
        (base == 0) & (np.signbit(base) | (count < 0))
    ):
        return None
    _, sizes = np.frexp(base)
    largest = int(np.max(np.abs(sizes), initial=0))
    if largest * abs(count) > int(np.finfo(dtype).maxexp) // 2:
        return None
    factor = (base, np.zeros_like(base))
    high, low = factor
    # The exponent's bits after the leading one, from the top.
    for bit in f"{abs(count):b}"[1:]:
        high, low = _pair_product((high, low), (high, low), splitter)
        if bit == "1":
            high, low = _pair_product((high, low), factor, splitter)
    if count > 0:
        return high + low
    inverse = one / high
    product, error = _two_product(inverse, high, splitter)
    return inverse + inverse * (((one - product) - error) - inverse * low)


def _wide_power(base: np.ndarray, exponent: np.ndarray) -> Any:
    """Evaluate a real power without NumPy's narrowing ``power`` ufunc."""
    dtype = base.dtype
    one = dtype.type(1)
    splitter = dtype.type(2 ** ((int(np.finfo(dtype).nmant) + 2) // 2) + 1)
    if exponent.ndim == 0:
        single = _single_exponent_power(base, exponent[()], splitter)
        if single is not None:
            return single[()]
    base, exponent = np.broadcast_arrays(base, exponent)
    two = dtype.type(2)
    finite = np.isfinite(exponent)
    whole = finite & (np.rint(exponent) == exponent)
    odd = whole & (np.fmod(np.where(finite, exponent, one), two) != 0)
    regular = (
        np.isfinite(base)
        & (base != 0)
        & finite
        & (exponent != 0)
        & ((base > 0) | whole)
    )
    magnitude = np.where(regular, np.abs(base), one)
    index = np.where(regular, exponent, one)
    # Past this the result over- or underflows whatever the base is (the
    # nearest base to 1 is one last place away), and the product splitting
    # stays finite.
    limit = np.ldexp(one, 2 * int(np.finfo(dtype).nmant))
    index = np.clip(index, -limit, limit)
    log_high, log_low = _wide_log(magnitude, splitter)
    product, product_error = _two_product(index, log_high, splitter)
    leading = _wide_exp(product, product_error + index * log_low)
    # A first power and a square are exact, or one rounding, by themselves.
    square = index == 2
    leading = np.where(square, magnitude, leading) * np.where(square, magnitude, one)
    leading = np.where(index == 1, magnitude, leading)
    result = np.where((base < 0) & odd, -leading, leading)
    if not np.all(regular):
        # The rest is NumPy's own, with its warnings: answers that depend only
        # on the side of 1 the base lies on and on the exponent's sign and
        # parity (or, for a negative base, on its being a fraction, which has no
        # real power), so small operands that float64 holds stand in for them.
        size = np.abs(base)
        side = np.where((size > 0) & (size < 1), one / two, base)
        side = np.where(size > 1, two, side)
        parity = np.where(odd, one, two)
        parity = np.where(finite & ~whole & (base < 0), one / two, parity)
        parity = np.where(np.isfinite(base) | whole, parity, two)
        special = np.power(
            np.where(np.isfinite(base) & ~finite, side, np.where(regular, one, base)),
            np.where(finite & (exponent != 0), np.copysign(parity, exponent), exponent),
        )
        result = np.where(regular, result, special)
    return result[()]


class _StrictFrozenPrecisionModel(BaseModel):
    """Shared strict immutable base for the runtime precision tree."""

    model_config = ConfigDict(extra="forbid", frozen=True)


#: Each removed precision field, and the message and hint naming what replaced
#: it.  ``coordinates`` and ``jones`` were top-level groups; ``source_positions``
#: was a ``sky_model`` key.
REMOVED_PRECISION_FIELDS: Final[dict[str, tuple[str, str]]] = {
    "coordinates": (
        "precision field 'coordinates' was removed before v1.0; nothing read it",
        "Delete the block. The phase path (baseline vectors, source positions, "
        "direction cosines, phase and phasor) is always float64.",
    ),
    "jones": (
        "precision field 'jones' was removed before v1.0; only its 'beam' field "
        "was read",
        "Delete the block. The Jones chain is composed at the 'accumulation' "
        "precision and the beam is evaluated at the 'default' precision.",
    ),
    "source_positions": (
        "precision field 'sky_model.source_positions' was removed before v1.0",
        "Delete the key. Source positions are part of the phase path and are "
        "always stored in float64.",
    ),
}

#: The removed fields that lived at the top of the precision tree.
REMOVED_TOP_LEVEL_PRECISION_FIELDS: Final[tuple[str, ...]] = ("coordinates", "jones")
#: The removed fields that lived under ``sky_model``.
REMOVED_SKY_MODEL_PRECISION_FIELDS: Final[tuple[str, ...]] = ("source_positions",)


#: Pydantic's built-in error types; any other type is a custom error.
_BUILTIN_ERROR_TYPES: Final[frozenset[str]] = frozenset(get_args(ErrorType))


def _removed_field_error(name: str, value: object) -> InitErrorDetails:
    message, hint = REMOVED_PRECISION_FIELDS[name]
    return InitErrorDetails(
        type=PydanticCustomError(
            "removed_precision_field",
            "{message}. {hint}",
            {"field": name, "message": message, "hint": hint},
        ),
        loc=(name,),
        input=value,
    )


def _reraised(error: Any) -> InitErrorDetails:
    """Rebuild one reported error so it can be raised again with others."""
    kind = str(error["type"])
    context = cast("dict[str, Any]", error.get("ctx") or {})
    if kind in _BUILTIN_ERROR_TYPES:
        detail = InitErrorDetails(
            type=cast("ErrorType", kind), loc=error["loc"], input=error["input"]
        )
        if context:
            detail["ctx"] = context
        return detail
    template = str(error["msg"])
    return InitErrorDetails(
        # A custom error re-raised verbatim: its type and formatted message
        # come from pydantic, not from user text.
        type=PydanticCustomError(
            cast("LiteralString", kind),
            cast("LiteralString", template),
            context or None,
        ),
        loc=error["loc"],
        input=error["input"],
    )


def validate_without_removed_fields(
    title: str,
    data: Any,
    handler: Callable[[Any], Any],
    removed: tuple[str, ...],
) -> Any:
    """Validate a precision mapping, reporting removed fields with the rest.

    Each removed field becomes a ``removed_precision_field`` error at its own
    location, naming what replaced it; the remaining keys are validated as
    usual, and every error is raised together, so a removed field never hides
    another error of the same block.
    """
    present = (
        [name for name in removed if name in cast("Mapping[object, object]", data)]
        if isinstance(data, Mapping)
        else []
    )
    if not present:
        return handler(data)
    mapping = cast("Mapping[str, object]", data)
    errors = [_removed_field_error(name, mapping[name]) for name in present]
    try:
        handler({key: value for key, value in mapping.items() if key not in removed})
    except ValidationError as error:
        errors.extend(_reraised(item) for item in error.errors())
    raise ValidationError.from_exception_data(title, errors)


def reject_removed_precision_fields(data: Any, removed: tuple[str, ...]) -> Any:
    """Refuse a removed precision field, naming what replaced it.

    Raised as a ``removed_precision_field`` error whose context carries the
    field name, so a configuration document can report it at the field's own
    path with the document's guidance.
    """
    result: Any = data
    keys = (
        cast("Mapping[object, object]", data).keys()
        if isinstance(data, Mapping)
        else ()
    )
    for name in removed:
        if name in keys:
            message, hint = REMOVED_PRECISION_FIELDS[name]
            raise PydanticCustomError(
                "removed_precision_field",
                "{message}. {hint}",
                {"field": name, "message": message, "hint": hint},
            )
    return result


# =============================================================================
# Sky Model Precision Configuration
# =============================================================================


class SkyModelPrecision(_StrictFrozenPrecisionModel):
    """Precision settings for sky model data storage.

    Controls the numerical precision of the non-positional arrays stored
    inside ``SkyModel``.  Source positions (RA/Dec) are part of the phase path
    and are always stored in ``float64``; they have no key here.

    Attributes
    ----------
    flux : str
        Precision for flux density and Stokes parameters.
    spectral_index : str
        Precision for power-law spectral index arrays.
    healpix_maps : str
        Precision for HEALPix brightness temperature maps.
    """

    flux: PrecisionLevel = Field(
        default="float64", description="Flux density and Stokes parameter precision"
    )
    spectral_index: PrecisionLevel = Field(
        default="float64", description="Power-law spectral index precision"
    )
    healpix_maps: PrecisionLevel = Field(
        default="float64", description="HEALPix brightness temperature map precision"
    )

    @model_validator(mode="wrap")
    @classmethod
    def reject_removed_fields(cls, data: Any, handler: Any) -> Any:
        return validate_without_removed_fields(
            cls.__name__, data, handler, REMOVED_SKY_MODEL_PRECISION_FIELDS
        )

    @field_validator("*", mode="before")
    @classmethod
    def validate_precision(cls, v: Any) -> str:
        if isinstance(v, str) and v in VALID_PRECISIONS:
            return v
        raise ValueError(f"Invalid precision: {v}. Must be one of {VALID_PRECISIONS}")

    def get_dtype(self, component: str, backend: str = "numpy") -> Any:
        """Get real dtype for a specific sky model component.

        Parameters
        ----------
        component : str
            ``"flux"``, ``"spectral_index"`` or ``"healpix_maps"``; or
            ``"source_positions"``, which is always ``float64`` (phase path).
        backend : str
            Backend name for compatibility checking.

        Returns
        -------
        dtype
            NumPy dtype.
        """
        if component == "source_positions":
            return PHASE_PATH_REAL_DTYPE
        precision = getattr(self, component)
        return get_real_dtype(precision, backend)


# =============================================================================
# Main Precision Configuration
# =============================================================================

#: Each removed preset name and the preset that replaces it.
REMOVED_PRESET_REPLACEMENTS: Final[dict[str, str]] = {
    "fast": "mixed",
    "standard": "double",
    "precise": "extended",
    "ultra": "extended",
}

#: The preset names, in order of increasing width.
PRESET_NAMES: Final[tuple[str, ...]] = ("single", "mixed", "double", "extended")


def removed_preset_message(name: str) -> str:
    """Return the guidance for a removed preset name."""
    return (
        f"precision preset {name!r} was renamed; use "
        f"{REMOVED_PRESET_REPLACEMENTS[name]!r}. Presets are named by content: "
        "'single' (float32 except the float64 phase path), 'mixed' (float64 "
        "phase path and accumulation, float32 elsewhere), 'double' (float64), "
        "'extended' (float128 where available)."
    )


if TYPE_CHECKING:
    # Type checkers see pydantic's own metaclass, so the model's fields and
    # constructor stay visible to them; the lookup hook only changes a message.
    _PrecisionConfigMeta = ModelMetaclass
else:

    class _PrecisionConfigMeta(ModelMetaclass):
        """Name the replacement when a removed preset factory is looked up.

        ``getattr(PrecisionConfig, "standard")`` raises ``AttributeError`` with
        the same message as every other route, so ``hasattr`` stays ``False``.
        """

        def __getattr__(cls, item: str) -> Any:
            if item in REMOVED_PRESET_REPLACEMENTS:
                raise AttributeError(removed_preset_message(item))
            return super().__getattr__(item)


class PrecisionConfig(_StrictFrozenPrecisionModel, metaclass=_PrecisionConfigMeta):
    """Main precision configuration for RadioSim simulations.

    Every key here is dispatched.  The phase path (baseline vectors, source
    positions, direction cosines, the phase argument and the phasor) is
    ``float64``/``complex128`` under every configuration and has no key.

    Attributes
    ----------
    default : str
        Compute precision: direction-dependent and source arrays outside the
        phase path, and the beam evaluation dtype.
    accumulation : str
        Precision of the Jones chain and of visibility accumulation.
    output : str
        Precision of the output visibilities.
    sky_model : SkyModelPrecision
        Storage precision of sky-model flux, spectral index and HEALPix maps.

    Examples
    --------
    >>> config = PrecisionConfig.double()
    >>> config = PrecisionConfig.mixed()
    >>> config = PrecisionConfig(default="float64", output="float32")
    """

    default: PrecisionLevel = Field(
        default="float64", description="Compute precision outside the phase path"
    )
    accumulation: PrecisionLevel = Field(
        default="float64", description="Visibility accumulation precision"
    )
    output: PrecisionLevel = Field(
        default="float64", description="Output visibility precision"
    )
    sky_model: SkyModelPrecision = Field(
        default_factory=SkyModelPrecision,
        description="Sky model data precision settings",
    )

    @model_validator(mode="wrap")
    @classmethod
    def reject_removed_fields(cls, data: Any, handler: Any) -> Any:
        return validate_without_removed_fields(
            cls.__name__, data, handler, REMOVED_TOP_LEVEL_PRECISION_FIELDS
        )

    @field_validator("default", "accumulation", "output", mode="before")
    @classmethod
    def validate_precision(cls, v: Any) -> str:
        if isinstance(v, str) and v in VALID_PRECISIONS:
            return v
        raise ValueError(f"Invalid precision: {v}. Must be one of {VALID_PRECISIONS}")

    # =========================================================================
    # Preset Factory Methods
    # =========================================================================

    @classmethod
    def single(cls) -> PrecisionConfig:
        """``float32`` everywhere except the fixed ``float64`` phase path.

        Compute, accumulation, output, sky flux, spectral index and HEALPix
        maps are ``float32``.  The like-for-like setting for single-precision
        modes of other simulators, except that RadioSim's phase path stays
        ``float64``.
        """
        return cls(
            default="float32",
            accumulation="float32",
            output="float32",
            sky_model=SkyModelPrecision(
                flux="float32", spectral_index="float32", healpix_maps="float32"
            ),
        )

    @classmethod
    def mixed(cls) -> PrecisionConfig:
        """``float64`` phase path and accumulation, ``float32`` elsewhere.

        Compute, output, sky flux, spectral index and HEALPix maps are
        ``float32``; the Jones chain and accumulation are ``float64``.
        """
        return cls(
            default="float32",
            accumulation="float64",
            output="float32",
            sky_model=SkyModelPrecision(
                flux="float32", spectral_index="float32", healpix_maps="float32"
            ),
        )

    @classmethod
    def double(cls) -> PrecisionConfig:
        """``float64`` everywhere: compute, accumulation, output and sky storage,
        HEALPix maps included.
        """
        return cls(default="float64")

    @classmethod
    def extended(cls) -> PrecisionConfig:
        """``float128`` where available, ``float64`` phase path.

        Compute, accumulation, output, sky flux and spectral index are
        ``float128``; HEALPix maps are ``float64``.  ``float128`` exists only on
        the NumPy backend on platforms with an extended long double; a beam
        evaluated at ``float128`` needs ``complex256`` (analytic beams) and
        BeamFITS beams refuse it.
        """
        return cls(
            default="float128",
            accumulation="float128",
            output="float128",
            sky_model=SkyModelPrecision(
                flux="float128", spectral_index="float128", healpix_maps="float64"
            ),
        )

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def with_overrides(self, **kwargs: Any) -> PrecisionConfig:
        """Create a new config with specified overrides.

        Parameters
        ----------
        **kwargs
            Fields to override; ``sky_model`` may be a partial dict.

        Returns
        -------
        PrecisionConfig
            New configuration with overrides applied

        Examples
        --------
        >>> config = PrecisionConfig.mixed().with_overrides(output="float64")
        """
        data = self.model_dump()

        for key, value in kwargs.items():
            if key == "sky_model" and isinstance(value, dict):
                data[key].update(value)
            else:
                data[key] = value

        return PrecisionConfig(**data)

    def get_real_dtype(
        self, component: str, sub_component: str | None = None, backend: str = "numpy"
    ) -> Any:
        """Get real dtype for a component.

        Parameters
        ----------
        component : str
            ``"default"``, ``"accumulation"``, ``"output"``, ``"sky_model"``
            (with ``sub_component``) or ``"phase"`` (always ``float64``).
        sub_component : str, optional
            Sky-model component.
        backend : str
            Backend name for compatibility

        Returns
        -------
        dtype
            NumPy dtype
        """
        if component == "phase":
            return PHASE_PATH_REAL_DTYPE
        if component == "sky_model" and sub_component:
            return self.sky_model.get_dtype(sub_component, backend)
        if component in ("accumulation", "output", "default"):
            precision = getattr(self, component)
            return get_real_dtype(precision, backend)
        return get_real_dtype(self.default, backend)

    def get_complex_dtype(
        self, component: str, sub_component: str | None = None, backend: str = "numpy"
    ) -> Any:
        """Get complex dtype for a component.

        Parameters
        ----------
        component : str
            ``"default"``, ``"accumulation"``, ``"output"`` or ``"phase"``
            (always ``complex128``).
        sub_component : str, optional
            Unused; accepted for call-signature symmetry.
        backend : str
            Backend name for compatibility

        Returns
        -------
        dtype
            NumPy complex dtype
        """
        del sub_component
        if component == "phase":
            return PHASE_PATH_COMPLEX_DTYPE
        if component in ("accumulation", "output", "default"):
            precision = getattr(self, component)
            return get_complex_dtype(precision, backend)
        return get_complex_dtype(self.default, backend)

    def estimate_memory_factor(self) -> float:
        """Estimate memory usage factor relative to float64 baseline.

        Returns
        -------
        float
            Approximate memory multiplier (1.0 = float64 baseline)
        """
        weights = {"default": 0.3, "accumulation": 0.5, "output": 0.2}
        size_factors = {"float32": 0.5, "float64": 1.0, "float128": 2.0}
        return sum(
            weight * size_factors[getattr(self, field)]
            for field, weight in weights.items()
        )

    def validate_for_backend(self, backend_name: str) -> list[str]:
        """Check compatibility with a backend and return warnings.

        Parameters
        ----------
        backend_name : str
            Backend name ("numpy", "jax", "dask")

        Returns
        -------
        list of str
            Warning messages for incompatible settings
        """
        warnings_list: list[str] = []
        float128_fields: list[str] = []

        for field in ("default", "accumulation", "output"):
            if getattr(self, field) == "float128":
                float128_fields.append(field)

        for field in type(self.sky_model).model_fields:
            if getattr(self.sky_model, field) == "float128":
                float128_fields.append(f"sky_model.{field}")

        if backend_name in ("jax", "dask"):
            if float128_fields:
                warnings_list.append(
                    f"float128 not supported on {backend_name} backend. "
                    f"The following will fall back to float64: {float128_fields}"
                )

        if backend_name == "numpy" and float128_fields:
            if not FLOAT128_AVAILABLE:
                warnings_list.append(
                    "float128 not available on this platform for requested "
                    f"precision fields: {float128_fields}"
                )
            elif not COMPLEX256_AVAILABLE:
                complex256_fields = [
                    field
                    for field in float128_fields
                    if field in {"default", "accumulation", "output"}
                ]
                if complex256_fields:
                    warnings_list.append(
                        "complex256 not available on this platform for requested "
                        f"precision fields: {complex256_fields}"
                    )

        return warnings_list


# =============================================================================
# Helper Functions
# =============================================================================


def resolve_precision(precision: str | PrecisionConfig | None) -> PrecisionConfig:
    """Resolve precision argument to a PrecisionConfig.

    Parameters
    ----------
    precision : str, PrecisionConfig, or None
        Precision specification:

        - None: Use the ``double`` preset
        - str: Preset name (``single``, ``mixed``, ``double``, ``extended``)
          or precision level (``float32``, ``float64``, ``float128``)
        - PrecisionConfig: Use directly

    Returns
    -------
    PrecisionConfig
        Resolved configuration

    Raises
    ------
    ValueError
        For a removed preset name (``fast``, ``standard``, ``precise``,
        ``ultra``), naming its replacement, or an unknown name.
    """
    if precision is None:
        return PrecisionConfig.double()

    if isinstance(precision, PrecisionConfig):
        return precision

    if isinstance(precision, str):
        if precision in REMOVED_PRESET_REPLACEMENTS:
            raise ValueError(removed_preset_message(precision))
        presets = {name: getattr(PrecisionConfig, name) for name in PRESET_NAMES}
        if precision in presets:
            return presets[precision]()

        # A bare precision level sets the compute precision; accumulation,
        # output and sky storage keep their declared defaults.
        if precision in VALID_PRECISIONS:
            return PrecisionConfig(default=cast(PrecisionLevel, precision))

        raise ValueError(
            f"Unknown precision: {precision}. "
            f"Use preset name ({list(presets.keys())}) or "
            f"precision level ({sorted(VALID_PRECISIONS)})"
        )

    raise TypeError(
        f"precision must be str, PrecisionConfig, or None, got {type(precision)}"
    )


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Types
    "PrecisionLevel",
    "VALID_PRECISIONS",
    # Platform info
    "FLOAT128_AVAILABLE",
    "COMPLEX256_AVAILABLE",
    # Phase path
    "PHASE_PATH_REAL_DTYPE",
    "PHASE_PATH_COMPLEX_DTYPE",
    # Dtype helpers
    "get_real_dtype",
    "get_complex_dtype",
    "get_dtype_size",
    # Exact constants at the working precision
    "prefactor_dtype",
    "exact_fraction",
    "round_fraction",
    # Config classes
    "SkyModelPrecision",
    "PrecisionConfig",
    # Presets
    "PRESET_NAMES",
    "REMOVED_PRESET_REPLACEMENTS",
    "removed_preset_message",
    # Removed fields
    "REMOVED_PRECISION_FIELDS",
    "REMOVED_SKY_MODEL_PRECISION_FIELDS",
    "REMOVED_TOP_LEVEL_PRECISION_FIELDS",
    "reject_removed_precision_fields",
    "validate_without_removed_fields",
    # Helper functions
    "resolve_precision",
]
