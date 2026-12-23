"""Physical constants and unit-conversion helpers for sky models."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import lru_cache
from typing import Any

import numpy as np

from radiosim.core.precision import exact_fraction, prefactor_dtype, round_fraction

# =============================================================================
# Enums
# =============================================================================


class BrightnessConversion(str, Enum):
    """Brightness temperature conversion method.

    Inherits from ``str`` so that enum members can be passed directly to
    functions with ``method: str`` parameters (e.g. ``method=BrightnessConversion.PLANCK``
    works because the member IS the string ``"planck"``).
    """

    PLANCK = "planck"
    RAYLEIGH_JEANS = "rayleigh-jeans"


class SpectralType(str, Enum):
    """Active spectral model for a point-source payload.

    The representations are layered, not mutually exclusive (``spectral_index``
    is term 0 of ``spectral_coeffs``); this enum names which one *drives*
    flux evaluation, using the same precedence as the materialization path:
    a per-channel ``spectrum`` wins over an ordinary polynomial, which wins
    over a log-polynomial, which wins over a bare power law.

    ``ORDINARY_POLYNOMIAL`` is the WSClean/DP3 ``LogarithmicSI=false`` form,
    ``S(nu) = I + sum_k c_k (nu/nu0 - 1)**(k+1)`` in Jy, carried by the rows of
    ``spectral_coeffs`` that ``PointSourceData.ordinary_polynomial_mask``
    selects. ``LOG_POLYNOMIAL`` is the ``LogarithmicSI=true`` form,
    ``log10 S = log10 I + sum_k c_k (log10(nu/nu0))**(k+1)``.

    Introspection and exclusivity
    -----------------------------
    To inspect *all* populated representations (not just the driving one) use
    :attr:`PointSourceData.populated_spectral_fields`, which returns the
    ``frozenset`` of :class:`SpectralType` members actually carried by a
    payload. Construction permits co-population (the layered design is
    intentional); callers that contractually require a single representation
    opt in to the exclusivity gate via
    :meth:`PointSourceData.assert_single_spectral_representation`, which raises
    when more than one *higher-order* representation (log-polynomial /
    per-channel) is populated. The bare power law is always allowed.
    """

    POWER_LAW = "power_law"
    LOG_POLYNOMIAL = "log_polynomial"
    ORDINARY_POLYNOMIAL = "ordinary_polynomial"
    PER_CHANNEL = "per_channel"
    PIECEWISE_POWER_LAW = "piecewise_power_law"


# =============================================================================
# Physical Constants
# =============================================================================

K_BOLTZMANN = 1.380649e-23  # Boltzmann constant (J/K)
C_LIGHT = 299792458  # Speed of light (m/s)
H_PLANCK = 6.62607015e-34  # Planck constant (J·s)

#: The jansky in SI units (W m^-2 Hz^-1), exact.
_JANSKY_SI = Fraction(1, 10**26)

#: The defining SI values of k_B, c and h as exact rationals, read from their
#: decimal strings (never from the rounded floats above), so a prefactor formed
#: from them is exact before it is rounded to the working precision.
_K_EXACT = Fraction("1.380649e-23")
_C_EXACT = Fraction(299792458)
_H_EXACT = Fraction("6.62607015e-34")

#: pi to 80 significant digits. A float64 result built from it is the correctly
#: rounded value of the expression with the true pi unless that value lies within
#: about 1e-79 (relative) of a rounding midpoint.
_PI = Fraction(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862090"
)


@dataclass(frozen=True)
class ExactScale:
    """A unit scale kept exact as ``rational * pi**pi_power``.

    Astropy hands a unit's scale over as a rounded float: ``kJy/sr`` as
    1000.0000000000001 and ``Jy/deg2`` as ``(180/pi)**2`` rounded. Rebuilt in this
    form (``Fraction(1000)``; ``Fraction(32400)`` with ``pi_power=-2``) the scale
    enters the Rayleigh-Jeans factor before that factor is rounded.
    """

    rational: Fraction
    pi_power: int = 0

    def exact_value(self) -> Fraction:
        """The scale as a fraction (pi to 80 digits when ``pi_power`` is not 0)."""
        return self.rational * _PI**self.pi_power

    @property
    def value(self) -> float:
        """The scale rounded once to float64."""
        return float(self.exact_value())


#: The scale of a unit that is already the canonical one.
UNIT_SCALE = ExactScale(Fraction(1))


def _exact_positive(value: float, name: str) -> Fraction:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"Rayleigh-Jeans conversion: {name} must be finite and positive, "
            f"got {value!r}."
        )
    return Fraction(value)


@lru_cache(maxsize=65536)
def _kelvin_per_jansky(
    frequency: float, solid_angle: float, scale: ExactScale
) -> Fraction:
    numerator = scale.exact_value() * _JANSKY_SI * _C_EXACT**2
    denominator = (
        2
        * _K_EXACT
        * _exact_positive(frequency, "frequency") ** 2
        * _exact_positive(solid_angle, "solid angle")
    )
    return numerator / denominator


@lru_cache(maxsize=65536)
def _jansky_per_kelvin(frequency: float, solid_angle: float) -> Fraction:
    numerator = (
        2
        * _K_EXACT
        * _exact_positive(frequency, "frequency") ** 2
        * _exact_positive(solid_angle, "solid angle")
    )
    return numerator / (_C_EXACT**2 * _JANSKY_SI)


def _per_frequency(
    factor: Callable[[float], Fraction], frequency: Any, dtype: Any
) -> Any:
    """Round ``factor`` once per frequency to the prefactor dtype of ``dtype``.

    Values of ``float64`` or narrower get a ``float64`` factor (a Python float
    for a scalar frequency, as before); wider values get the factor rounded
    once to their own width.
    """
    work = prefactor_dtype(dtype)
    frequencies = np.asarray(frequency, dtype=np.float64)
    if work == np.float64:
        if frequencies.ndim == 0:
            return float(factor(float(frequencies)))
        return np.array(
            [float(factor(float(value))) for value in frequencies.ravel()],
            dtype=np.float64,
        ).reshape(frequencies.shape)
    if frequencies.ndim == 0:
        return round_fraction(factor(float(frequencies)), work)
    return np.array(
        [round_fraction(factor(float(value)), work) for value in frequencies.ravel()],
        dtype=work,
    ).reshape(frequencies.shape)


def rayleigh_jeans_kelvin_per_jansky(
    frequency: Any,
    solid_angle: float,
    *,
    dtype: Any,
    scale: ExactScale = UNIT_SCALE,
) -> Any:
    """Kelvin per jansky in the Rayleigh-Jeans law, ``c^2 / (2 k_B nu^2 Omega)``.

    This is the one flux-to-temperature factor of RadioSim: every Rayleigh-Jeans
    conversion from Jy (or Jy/sr, with ``solid_angle=1``) to kelvin multiplies its
    values by it, so the same value gives the same bits at every site.

    The factor is evaluated in exact rational arithmetic from the exact SI
    (CODATA 2018) values of c and k_B, the float64 ``frequency`` and
    ``solid_angle`` taken as exact, and ``scale`` (the stored unit in Jy or
    Jy/sr), and rounded once to :func:`~radiosim.core.precision.prefactor_dtype`
    of ``dtype``. A conversion ``value * factor`` is therefore within 1.5 ulp of
    the exact result.

    Parameters
    ----------
    frequency : float or array_like
        Frequency in Hz, finite and positive.
    solid_angle : float
        Solid angle in sr, finite and positive (1 for a surface brightness).
    dtype : dtype
        Dtype of the values the factor multiplies. The factor is ``float64``
        for ``float64`` and narrower values, and rounded once at the values' own
        width when they are wider (``extended`` on x86-64).
    scale : ExactScale
        Jy (or Jy/sr) per stored unit.

    Returns
    -------
    float or np.ndarray or np.floating
        The factor: a Python float for a scalar ``frequency`` at ``float64``,
        a scalar of the wider dtype otherwise.
    """

    def factor(value: float) -> Fraction:
        return _kelvin_per_jansky(value, float(solid_angle), scale)

    return _per_frequency(factor, frequency, dtype)


#: Canonical synchrotron spectral index used as the default scaling exponent
#: for flux-completeness/threshold extrapolation across frequency. A single
#: source of truth so the sharp accept/reject boundaries in the disjointness
#: checks and the realistic-foreground recipe cannot drift apart.
SYNCHROTRON_SPECTRAL_INDEX = -0.7

#: Default ``(mean, sigma)`` for per-source spectral-index draws in the Poisson
#: sub-threshold confusion layer. The steeper mean reflects the conventional
#: faint, synchrotron-dominated low-frequency source population assumption.
DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST = (-0.8, 0.2)

#: Default ``(mean, sigma)`` for per-source spectral-index draws in the
#: extragalactic point-source foreground loader. Mittal et al. 2024
#: (MNRAS 534, 1317) draw temperature spectral indices beta ~ N(2.681, 0.5)
#: with T ∝ nu^-beta; RadioSim's flux convention is
#: S(nu) = S0 (nu/nu0)^spectral_index, so spectral_index = 2 - beta.
DEFAULT_EXTRAGALACTIC_SPECTRAL_INDEX_DIST = (-0.681, 0.5)


def _resolve_brightness_method(method: str) -> str:
    """Return the canonical brightness-convention literal or raise."""
    try:
        return BrightnessConversion(method).value
    except ValueError:
        raise ValueError(
            "brightness conversion method must be 'rayleigh-jeans' or 'planck', "
            f"got {method!r}."
        ) from None


#: Guidance appended to every Planck-domain rejection.
_PLANCK_DOMAIN_GUIDANCE = (
    "Radio sky maps written in kelvin (GSM, LFSM, Haslam, 21-cm cubes, "
    "mean-subtracted or interferometric maps, skyh5) are Rayleigh-Jeans "
    "brightness temperatures; use brightness_conversion='rayleigh-jeans' for "
    "them. Select 'planck' only for maps that really are thermodynamic "
    "temperatures, which are strictly positive."
)


def require_planck_temperatures(temperature: np.ndarray, *, context: str) -> None:
    """Reject Stokes-I temperatures outside the domain of the Planck law.

    ``brightness_conversion='planck'`` reads kelvin as a *thermodynamic*
    temperature and converts it with ``B_nu(T) = 2 h nu^3 / c^2 /
    (exp(h nu / k T) - 1)``, which is defined only for finite ``T > 0``.  A
    pixel with ``T <= 0`` or a non-finite value therefore has no Planck flux
    density, and RadioSim never zeroes or clips it silently: this raises a
    ``ValueError`` naming the offending pixel count and the convention.

    Parameters
    ----------
    temperature : np.ndarray
        Stokes-I brightness temperatures in K (any shape).
    context : str
        Caller label included in the error message.

    Raises
    ------
    ValueError
        If any element is ``<= 0`` or non-finite.
    """
    values = np.asarray(temperature)
    finite = np.isfinite(values)
    bad = ~(finite & (values > 0))
    n_bad = int(np.count_nonzero(bad))
    if n_bad == 0:
        return
    n_non_finite = int(np.count_nonzero(~finite))
    finite_bad = values[bad & finite]
    minimum = (
        f"; minimum finite offending value {float(finite_bad.min()):.6g} K"
        if finite_bad.size
        else ""
    )
    raise ValueError(
        f"{context}: brightness_conversion='planck' is undefined for "
        f"{n_bad} of {values.size} Stokes-I pixel(s) with T <= 0 K or a "
        f"non-finite value ({n_non_finite} non-finite{minimum}). The Planck "
        "law requires a finite thermodynamic temperature T > 0 K, so these "
        "pixels cannot be converted and are not zeroed. "
        f"{_PLANCK_DOMAIN_GUIDANCE}"
    )


def _planck_prefactors(frequency: Any, solid_angle: Any, dtype: Any) -> tuple[Any, Any]:
    """The two Planck prefactors in jansky and kelvin, rounded once to ``dtype``.

    ``amplitude = 2 h nu^3 Omega / (c^2 * 1 Jy)`` and ``x_scale = h nu / k``,
    from the exact SI values and the given ``frequency`` and ``solid_angle``
    taken as exact, so that ``S = amplitude / expm1(x_scale / T)`` and
    ``T = x_scale / log1p(amplitude / S)``. Used where the values are wider
    than ``float64``; a frequency array gives arrays broadcasting against it.
    """
    work = np.dtype(dtype)
    omega = exact_fraction(solid_angle)
    frequencies = np.asarray(frequency)

    def pair(value: Any) -> tuple[Any, Any]:
        nu = exact_fraction(value)
        amplitude = 2 * _H_EXACT * nu**3 * omega / (_C_EXACT**2 * _JANSKY_SI)
        return round_fraction(amplitude, work), round_fraction(
            _H_EXACT * nu / _K_EXACT, work
        )

    if frequencies.ndim == 0:
        return pair(frequencies)
    pairs = [pair(value) for value in frequencies.ravel()]
    amplitudes = np.array([a for a, _ in pairs], dtype=work).reshape(frequencies.shape)
    scales = np.array([x for _, x in pairs], dtype=work).reshape(frequencies.shape)
    return amplitudes, scales


def brightness_temp_to_flux_density(
    temperature: np.ndarray,
    frequency: float,
    solid_angle: float,
    method: str = "rayleigh-jeans",
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """
    Convert brightness temperature to flux density in Jy.

    Parameters
    ----------
    temperature : np.ndarray
        Brightness temperature in Kelvin.
    frequency : float
        Frequency in Hz.
    solid_angle : float
        Solid angle in steradians.
    method : {"rayleigh-jeans", "planck"}, default="rayleigh-jeans"
        Temperature convention of ``temperature``. ``"rayleigh-jeans"``
        (the default) treats it as a Rayleigh-Jeans brightness temperature,
        ``T_RJ = c^2 I / (2 k nu^2)``, which is how radio sky maps in kelvin
        are written; the conversion is linear and sign-preserving, so zero and
        negative temperatures (mean-subtracted maps) are valid. ``"planck"``
        treats it as a thermodynamic temperature and applies the exact Planck
        law; every element must then be finite and strictly positive, or
        :func:`require_planck_temperatures` raises ``ValueError``.
    dtype : np.dtype or type, default=np.float64
        Working precision for the conversion.  The Planck formula involves
        ``expm1(hν/kT)`` which can lose precision in float32; use float64
        or higher for accurate results.

    Returns
    -------
    np.ndarray
        Flux density in Jy.
    """
    method = _resolve_brightness_method(method)
    temperature = np.asarray(temperature, dtype=dtype)
    if method == "rayleigh-jeans":
        # S = T x (2 k_B nu^2 Omega / c^2) / 1e-26, the factor rounded once.
        factor = np.asarray(
            rayleigh_jeans_factor(frequency, solid_angle, dtype=temperature.dtype)
        )
        return (temperature * factor).astype(dtype, copy=False)

    # Planck-exact: S = (2hν³/c²) / expm1(hν/kT) × Ω / 1e-26
    require_planck_temperatures(temperature, context="brightness_temp_to_flux_density")
    if prefactor_dtype(temperature.dtype) != np.float64:
        # Both prefactors exact, rounded once to the temperatures' own width.
        amplitude, x_scale = _planck_prefactors(
            frequency, solid_angle, temperature.dtype
        )
        return amplitude / np.expm1(x_scale / temperature)
    x = H_PLANCK * frequency / (K_BOLTZMANN * temperature)
    intensity = (2 * H_PLANCK * frequency**3 / C_LIGHT**2) / np.expm1(x)
    return intensity * solid_angle / 1e-26


def flux_density_to_brightness_temp(
    flux_jy: np.ndarray,
    frequency: float,
    solid_angle: float,
    method: str = "rayleigh-jeans",
    dtype: np.dtype | type = np.float64,
    *,
    zero_flux_is_empty: bool = False,
) -> np.ndarray:
    """
    Convert flux density in Jy to brightness temperature in Kelvin.

    Parameters
    ----------
    flux_jy : np.ndarray
        Flux density in Jy.
    frequency : float
        Frequency in Hz.
    solid_angle : float
        Solid angle in steradians.
    method : {"rayleigh-jeans", "planck"}, default="rayleigh-jeans"
        Output temperature convention. ``"rayleigh-jeans"`` (the default) is
        linear and sign-preserving. ``"planck"`` inverts the exact Planck law
        and requires every flux density to be finite and strictly positive.
    dtype : np.dtype or type, default=np.float64
        Working precision for the conversion.
    zero_flux_is_empty : bool, default False
        Planck only. When True, an exactly-zero flux density (an empty pixel
        of a rasterized point-source map) maps to exactly 0 K, the
        ``T -> 0+`` limit of the inverse Planck law, instead of raising.
        Negative and non-finite flux densities still raise. Note that a map
        holding such 0 K pixels is itself outside the forward Planck domain
        (:func:`require_planck_temperatures`) and is rejected if it is later
        converted back under ``"planck"``.

    Returns
    -------
    np.ndarray
        Brightness temperature in Kelvin.
    """
    method = _resolve_brightness_method(method)
    flux_jy = np.asarray(flux_jy, dtype=dtype)
    if method == "rayleigh-jeans":
        # T = S x c^2 / (2 k_B nu^2 Omega) x 1e-26, the factor rounded once.
        factor = np.asarray(
            rayleigh_jeans_kelvin_per_jansky(
                frequency, solid_angle, dtype=flux_jy.dtype
            )
        )
        return (flux_jy * factor).astype(dtype, copy=False)

    # Planck-exact: T = hν / (k ln(1 + 2hν³/(c² I_ν)))
    # where I_ν = S × 1e-26 / Ω
    finite = np.isfinite(flux_jy)
    allowed = finite & (flux_jy > 0)
    if zero_flux_is_empty:
        allowed |= flux_jy == 0
    n_bad = int(np.count_nonzero(~allowed))
    if n_bad:
        finite_bad = flux_jy[~allowed & finite]
        minimum = (
            f"; minimum finite offending value {float(finite_bad.min()):.6g} Jy"
            if finite_bad.size
            else ""
        )
        bound = "S < 0" if zero_flux_is_empty else "S <= 0"
        raise ValueError(
            "flux_density_to_brightness_temp: brightness_conversion='planck' "
            f"is undefined for {n_bad} of {flux_jy.size} Stokes-I pixel(s) "
            f"with {bound} Jy or a non-finite value "
            f"({int(np.count_nonzero(~finite))} non-finite{minimum}). The "
            "inverse Planck law requires a strictly positive intensity, so "
            "these pixels cannot be converted and are not zeroed. "
            f"{_PLANCK_DOMAIN_GUIDANCE}"
        )
    out = np.zeros_like(flux_jy)
    positive = flux_jy > 0
    if prefactor_dtype(flux_jy.dtype) != np.float64:
        # T = (h nu / k) / log1p(2 h nu^3 Omega 1e26 / (c^2 S)), both prefactors
        # exact and rounded once to the flux densities' own width.
        amplitude, x_scale = _planck_prefactors(frequency, solid_angle, flux_jy.dtype)
        out[positive] = x_scale / np.log1p(amplitude / flux_jy[positive])
        return out
    I_nu = flux_jy[positive] * 1e-26 / solid_angle
    ratio = 2 * H_PLANCK * frequency**3 / (C_LIGHT**2 * I_nu)
    out[positive] = H_PLANCK * frequency / (K_BOLTZMANN * np.log1p(ratio))
    return out


def rayleigh_jeans_factor(frequency: Any, solid_angle: float, *, dtype: Any) -> Any:
    """Jansky per kelvin in the Rayleigh-Jeans law, ``2 k_B nu^2 Omega / c^2``.

    The one temperature-to-flux factor of RadioSim: multiply brightness
    temperature (K) by it to get flux density (Jy). For the other direction
    multiply by :func:`rayleigh_jeans_kelvin_per_jansky`, not by the reciprocal
    of this factor, which would round twice.

    The factor is evaluated in exact rational arithmetic from the exact SI
    (CODATA 2018) values of c and k_B and the float64 ``frequency`` and
    ``solid_angle`` taken as exact, and rounded once to
    :func:`~radiosim.core.precision.prefactor_dtype` of ``dtype``.

    Parameters
    ----------
    frequency : float or array_like
        Frequency in Hz, finite and positive.
    solid_angle : float
        Solid angle in steradians (e.g. per-pixel solid angle), finite and
        positive.
    dtype : dtype
        Dtype of the temperatures the factor multiplies; as in
        :func:`rayleigh_jeans_kelvin_per_jansky`.

    Returns
    -------
    float or np.ndarray or np.floating
        Conversion factor in Jy/K: a Python float for a scalar ``frequency`` at
        ``float64``, a scalar of the wider dtype otherwise.
    """

    def factor(value: float) -> Fraction:
        return _jansky_per_kelvin(value, float(solid_angle))

    return _per_frequency(factor, frequency, dtype)
