"""Pure brightness-temperature and Stokes unit conversions for loaders.

Keeps flux-density ↔ brightness-temperature physics out of I/O, TAP, and
reprojection code in :mod:`radiosim.core.sky.loaders`.

Brightness-unit strings (FITS ``BUNIT``, skyh5 ``Data/stokes`` ``unit``
attributes, pyradiosky ``stokes`` quantities) are parsed by one helper,
:func:`parse_brightness_unit`, which delegates to :mod:`astropy.units` so SI
prefixes (``mK``, ``uJy/beam``, ``MJy/sr``), spacing and the FITS exponent
syntax are honoured exactly. Every parsed unit is reduced to one of four
canonical kinds — ``K``, ``Jy/sr``, ``Jy/beam``, ``Jy/pixel`` — plus the exact
multiplicative scale onto that canonical unit. An empty, missing or
unrecognised unit is an error; nothing defaults to Kelvin.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import astropy.units as u
import numpy as np

from ..containers.constants import (
    C_LIGHT,
    K_BOLTZMANN,
    flux_density_to_brightness_temp,
    rayleigh_jeans_factor,
)

BrightnessUnitKind = Literal["K", "Jy/sr", "Jy/beam", "Jy/pixel"]

#: Canonical brightness kinds, in the order reported by error messages.
BRIGHTNESS_UNIT_KINDS: tuple[BrightnessUnitKind, ...] = (
    "K",
    "Jy/sr",
    "Jy/beam",
    "Jy/pixel",
)

#: Example spellings named in error messages (every one of these parses).
ACCEPTED_BRIGHTNESS_UNIT_EXAMPLES: dict[BrightnessUnitKind, tuple[str, ...]] = {
    "K": ("K", "mK", "uK", "K_RJ", "K (RJ)"),
    "Jy/sr": ("Jy/sr", "mJy/sr", "MJy/sr"),
    "Jy/beam": ("Jy/beam", "JY/BEAM", "mJy/beam", "uJy/beam"),
    "Jy/pixel": ("Jy/pixel", "JY/PIXEL", "mJy/pixel"),
}

# Unprefixed canonical spellings accepted case-insensitively (whitespace
# removed). All-uppercase strings are matched *only* against this table: an
# uppercased prefix cannot distinguish milli (``m``) from mega (``M``), so
# ``MJY/SR`` or ``MK`` is rejected rather than guessed.
_CASE_INSENSITIVE_CANONICAL: dict[str, BrightnessUnitKind] = {
    "K": "K",
    "KELVIN": "K",
    "JY/SR": "Jy/sr",
    "JY/STERADIAN": "Jy/sr",
    "JY/BEAM": "Jy/beam",
    "JY/PIXEL": "Jy/pixel",
    "JY/PIX": "Jy/pixel",
}

# Rayleigh-Jeans qualifiers on a temperature unit (``K_RJ``, ``uK_RJ``,
# ``K (RJ)``). The qualifier names the convention the value already uses; it
# carries no scale.
_RJ_SUFFIX = re.compile(r"^(?P<base>.*?)\s*(?:_RJ|\(\s*RJ\s*\))$", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedBrightnessUnit:
    """A brightness unit reduced to a canonical kind and an exact scale.

    ``value_in_canonical = scale * value_in_original_unit``.
    """

    original: str
    kind: BrightnessUnitKind
    scale: float

    @property
    def is_flux_unit(self) -> bool:
        """True for the Jy-based kinds (anything but Kelvin)."""
        return self.kind != "K"


def _accepted_units_text(allowed: tuple[BrightnessUnitKind, ...]) -> str:
    parts = []
    for kind in allowed:
        examples = ", ".join(ACCEPTED_BRIGHTNESS_UNIT_EXAMPLES[kind])
        parts.append(f"{kind} (e.g. {examples})")
    return "; ".join(parts) + (
        ". Any SI prefix is accepted through astropy.units; an all-uppercase "
        "prefixed spelling (e.g. 'MJY/SR') is ambiguous and rejected"
    )


def _canonical_unit(kind: BrightnessUnitKind) -> Any:
    return {
        "K": u.K,
        "Jy/sr": u.Jy / u.sr,
        "Jy/beam": u.Jy / u.beam,
        "Jy/pixel": u.Jy / u.pix,
    }[kind]


def _is_linear_unit(unit: object) -> bool:
    """True for a unit that scales a quantity (``mK``), not a function unit.

    ``u.Unit("dex(K)")`` returns a logarithmic unit and ``u.Unit("(K, mK)")``
    a structured one; neither is a :class:`~astropy.units.UnitBase`, whatever
    astropy's annotations say.
    """
    return isinstance(unit, u.UnitBase)


def _classify_astropy_unit(
    unit: Any, allowed: tuple[BrightnessUnitKind, ...]
) -> tuple[BrightnessUnitKind, float] | None:
    for kind in allowed:
        target = _canonical_unit(kind)
        if unit.is_equivalent(target):
            return kind, float(unit.to(target))
    return None


def parse_brightness_unit(
    unit: Any,
    *,
    allowed: tuple[BrightnessUnitKind, ...] = BRIGHTNESS_UNIT_KINDS,
    source: str = "brightness unit",
) -> ParsedBrightnessUnit:
    """Parse a brightness unit into a canonical kind and an exact scale.

    Parameters
    ----------
    unit : str or astropy unit or None
        The declared unit: a FITS ``BUNIT`` string, a skyh5 ``unit``
        attribute, or an :class:`astropy.units.UnitBase`.
    allowed : tuple of str
        Canonical kinds the caller can handle. A unit of any other physical
        type is rejected.
    source : str
        Label naming where the unit came from, used in error messages.

    Returns
    -------
    ParsedBrightnessUnit

    Raises
    ------
    ValueError
        If the unit is missing, empty, unparseable, ambiguous, or not
        convertible to one of ``allowed`` without an equivalency.
    """
    accepted = _accepted_units_text(allowed)

    if isinstance(unit, u.UnitBase):
        original = unit.to_string()
        classified = _classify_astropy_unit(unit, allowed)
        if classified is None:
            raise ValueError(
                f"{source}: unit {original!r} is not a supported brightness "
                f"unit. Accepted units: {accepted}."
            )
        kind, scale = classified
        return ParsedBrightnessUnit(original=original, kind=kind, scale=scale)

    if unit is None:
        raise ValueError(
            f"{source}: no brightness unit is declared (got None). Declare the "
            f"unit explicitly; it is never assumed to be Kelvin. "
            f"Accepted units: {accepted}."
        )
    if isinstance(unit, bytes):
        unit = unit.decode("utf-8")
    if not isinstance(unit, str):
        raise ValueError(
            f"{source}: brightness unit must be a string, got "
            f"{type(unit).__name__} {unit!r}. Accepted units: {accepted}."
        )
    original = unit
    text = unit.strip()
    if not text:
        raise ValueError(
            f"{source}: brightness unit is empty ({original!r}). Declare the "
            f"unit explicitly; it is never assumed to be Kelvin. "
            f"Accepted units: {accepted}."
        )

    rj_match = _RJ_SUFFIX.match(text)
    rj_qualified = rj_match is not None and rj_match.group("base").strip() != ""
    if rj_qualified:
        assert rj_match is not None
        text = rj_match.group("base").strip()
    candidate_kinds: tuple[BrightnessUnitKind, ...] = (
        tuple(k for k in allowed if k == "K") if rj_qualified else allowed
    )

    def _reject(reason: str) -> ValueError:
        return ValueError(
            f"{source}: brightness unit {original!r} {reason}. "
            f"Accepted units: {accepted}."
        )

    squeezed = re.sub(r"\s+", "", text).upper()
    table_kind = _CASE_INSENSITIVE_CANONICAL.get(squeezed)

    def _from_table() -> ParsedBrightnessUnit:
        assert table_kind is not None
        if table_kind not in candidate_kinds:
            raise _reject("is not a supported brightness unit here")
        return ParsedBrightnessUnit(original=original, kind=table_kind, scale=1.0)

    if text == text.upper():
        # All-uppercase spellings (``JY/BEAM``, ``K``) are matched only
        # against the unprefixed canonical table, never handed to astropy:
        # ``MK`` would parse as megakelvin.
        if table_kind is not None:
            return _from_table()
        raise _reject(
            "is not an accepted spelling: all-uppercase units are matched only "
            "against the unprefixed canonical spellings (K, JY/SR, JY/BEAM, "
            "JY/PIXEL), because an uppercased SI prefix cannot distinguish "
            "milli 'm' from mega 'M'"
        )

    try:
        parsed = u.Unit(text, parse_strict="raise")
    except ValueError:
        if table_kind is not None:
            # Mixed-case canonical spelling such as ``Jy/Beam``.
            return _from_table()
        raise _reject("could not be parsed by astropy.units") from None

    if not _is_linear_unit(parsed):
        # A logarithmic unit (``dex(K)``, ``mag(K)``, ``dB(K)``) stores the
        # logarithm of a brightness, and a structured one (``(K, mK)``) several
        # quantities: neither is a brightness times a scale factor. astropy
        # would still hand back one number (10 for ``dex(K)``).
        raise _reject(
            "is a logarithmic or structured unit, not a brightness that can be "
            "scaled onto K or Jy"
        )
    classified = _classify_astropy_unit(parsed, candidate_kinds)
    if classified is None:
        raise _reject("is not a supported brightness unit")
    kind, scale = classified
    return ParsedBrightnessUnit(original=original, kind=kind, scale=scale)


def healpix_flux_row_to_brightness_temp(
    hp_map: np.ndarray,
    *,
    freq_hz: float,
    omega_pixel: float,
    is_stokes_i: bool,
    is_flux_unit: bool,
    brightness_conversion: str,
) -> np.ndarray:
    """Convert one HEALPix-projected FITS Stokes row to brightness temperature.

    A kelvin row passes through unchanged. A surface-brightness row (Jy/sr)
    is converted per pixel: Stokes I with ``brightness_conversion`` and
    Stokes Q/U/V always with the linear Rayleigh-Jeans law. Under
    ``"rayleigh-jeans"`` the Stokes-I conversion is linear and sign-
    preserving, so negative pixels (interferometric or mean-subtracted
    images) keep their sign. Under ``"planck"`` an exactly-zero pixel maps to
    0 K and a negative or non-finite pixel raises ``ValueError``; nothing is
    zeroed silently.
    """
    if not is_flux_unit:
        return hp_map

    flux_map = hp_map * omega_pixel
    if is_stokes_i:
        return flux_density_to_brightness_temp(
            flux_map,
            freq_hz,
            omega_pixel,
            method=brightness_conversion,
            zero_flux_is_empty=True,
        ).astype(hp_map.dtype, copy=False)

    return flux_map / rayleigh_jeans_factor(freq_hz, omega_pixel)


#: Canonical kinds a HEALPix Stokes payload (skyh5 / pyradiosky) may declare.
HEALPIX_STOKES_UNIT_KINDS: tuple[BrightnessUnitKind, ...] = ("K", "Jy/sr")


def _exact_unit_scale(scale: float) -> Fraction:
    """Return ``scale`` as a rational, undoing astropy's rounding of a prefix.

    A float within 2 ulp of a power of ten is that power of ten: astropy gives
    1000.0000000000001 for ``kJy/sr``. Any other scale (``Jy/deg2``) is kept.
    """
    power_of_ten = Fraction(10) ** round(math.log10(scale))
    if abs(Fraction(scale) - power_of_ten) <= 2 * Fraction(math.ulp(scale)):
        return power_of_ten
    return Fraction(scale)


#: Largest ``k`` for which ``10**k`` is exactly a float64 (``5**22 < 2**53``).
_LARGEST_EXACT_FLOAT_POWER_OF_TEN = 22


def _power_of_ten_exponent(exact: Fraction) -> int | None:
    """Return ``k`` when ``exact`` is ``10**k`` for an integer ``k``, else None."""
    exponent = round(math.log10(exact))
    return exponent if exact == Fraction(10) ** exponent else None


def _scale_by_power_of_ten_exactly(data: np.ndarray, exponent: int) -> np.ndarray:
    """Return the correctly rounded ``data * 10**exponent``, element by element.

    Each finite value is split into the integers of
    :meth:`float.as_integer_ratio` and divided as Python integers, which
    CPython rounds correctly (subnormal results included); a product too large
    for a float becomes the infinity of its sign, which is its correct
    rounding. NaN and infinities pass through, and the sign of zero is kept.
    This runs in Python, about a microsecond per value, so it is used only
    where ``10**exponent`` is not a float64.
    """
    flat = data.ravel()
    result = flat.copy()
    finite = np.isfinite(flat)
    scaled: list[float] = []
    if exponent < 0:
        divisor = 10**-exponent
        for value in flat[finite].tolist():
            numerator, denominator = float(value).as_integer_ratio()
            scaled.append(numerator / (denominator * divisor))
    else:
        factor = 10**exponent
        for value in flat[finite].tolist():
            numerator, denominator = float(value).as_integer_ratio()
            try:
                scaled.append((numerator * factor) / denominator)
            except OverflowError:
                scaled.append(math.copysign(math.inf, numerator))
    result[finite] = np.asarray(scaled, dtype=np.float64)
    return np.copysign(result, flat).reshape(data.shape)


def scale_by_unit(values: np.ndarray, scale: float) -> np.ndarray:
    """Return ``values`` times a unit's ``scale`` in float64.

    A power-of-ten scale (every SI prefix, ``qK`` to ``QK``) is applied
    exactly: every result is the correctly rounded product of the stored
    value and the exact ``10**k``. ``10**abs(k)`` is an exact float64 up to
    ``abs(k) = 22`` (``10**k`` itself is not, for negative ``k``), so for
    ``abs(k) <= 22`` the values are divided by ``10**-k`` or multiplied by
    ``10**k`` in NumPy, which IEEE arithmetic rounds correctly. Beyond that
    (``q``, ``r``, ``y``, ``Y``, ``R``, ``Q``) no float64 holds ``10**abs(k)``, so
    :func:`_scale_by_power_of_ten_exactly` computes each value in exact
    integer arithmetic, more slowly. Multiplying by the float ``0.001`` is not
    exact: it is one ulp off for some values. Any other scale is multiplied as
    the float it is.
    """
    data = np.asarray(values, dtype=np.float64)
    exponent = _power_of_ten_exponent(_exact_unit_scale(scale))
    if exponent is None:
        return data * scale
    if exponent < -_LARGEST_EXACT_FLOAT_POWER_OF_TEN:
        return _scale_by_power_of_ten_exactly(data, exponent)
    if exponent < 0:
        return data / float(10**-exponent)
    if exponent <= _LARGEST_EXACT_FLOAT_POWER_OF_TEN:
        return data * float(10**exponent)
    return _scale_by_power_of_ten_exactly(data, exponent)


def surface_brightness_to_kelvin(
    values: np.ndarray,
    *,
    scale: float,
    freq_hz: float | np.ndarray,
) -> np.ndarray:
    """Convert skyh5 HEALPix surface brightness to Rayleigh-Jeans Kelvin.

    This is the only ``Jy/sr`` conversion of the skyh5 loaders
    (``pyradiosky_file`` and ``skyh5_multifile``), so both return the same
    bits for the same file.

    Parameters
    ----------
    values : np.ndarray
        Stokes values in the stored unit.
    scale : float
        Jy/sr per stored unit (:attr:`ParsedBrightnessUnit.scale`).
    freq_hz : float or np.ndarray
        Frequency in Hz, finite and positive, broadcastable against ``values``.

    Returns
    -------
    np.ndarray
        Rayleigh-Jeans brightness temperature in K, float64.
    """
    # T = I c^2 / (2 k_B nu^2). The factor of each channel, unit prefix
    # included, is evaluated in exact rational arithmetic from the exact SI
    # (CODATA 2018) c and k_B and rounded once, and the product with the stored
    # value is rounded once, so a unit whose scale is a power of ten is within
    # 1.5 ulp of the exact result. Evaluating it in floating point rounds more
    # often: against the same exact result, for 100000 Jy/sr values, the largest
    # error is 1.44 ulp here, 3.78 ulp for ``flux_density_to_brightness_temp`` and
    # 5.61 ulp for pyradiosky's ``jansky_to_kelvin`` (means 0.35, 0.66 and 1.03).
    # Sample: 2000 frequencies from ``default_rng(2223)``, in order 1000
    # ``uniform(10e6, 50e9)``, 500 ``10**uniform(7, 11)`` and 500
    # ``round(uniform(10, 1500), 3) * 1e6`` Hz; for each, 50 values
    # ``lognormal(0, 6)`` times ``choice([-1, 1])`` from one ``default_rng(9)``.
    jansky = Fraction(1, 10**26)
    numerator = _exact_unit_scale(scale) * jansky * Fraction(C_LIGHT) ** 2
    two_boltzmann = 2 * Fraction(str(K_BOLTZMANN))
    frequencies = np.asarray(freq_hz, dtype=np.float64)
    factors = np.array(
        [
            float(numerator / (two_boltzmann * Fraction(float(frequency)) ** 2))
            for frequency in frequencies.ravel()
        ],
        dtype=np.float64,
    ).reshape(frequencies.shape)
    return np.asarray(values, dtype=np.float64) * factors


def skyh5_stokes_slice_to_kelvin(
    stokes_slice: np.ndarray,
    *,
    unit: Any,
    freq_hz: float,
    source: str = "skyh5 Data/stokes unit",
) -> np.ndarray:
    """Convert a HEALPix skyh5 Stokes slice to Kelvin.

    Any temperature unit (``K``, ``mK``, ``uK``, ...) is scaled onto Kelvin.
    Any surface-brightness unit (``Jy/sr`` with any SI prefix) is converted to
    K_RJ at ``freq_hz`` by :func:`surface_brightness_to_kelvin`. Every other
    unit, including an empty one, raises ``ValueError``.
    """
    parsed = parse_brightness_unit(
        unit, allowed=HEALPIX_STOKES_UNIT_KINDS, source=source
    )
    values = np.asarray(stokes_slice)
    if parsed.kind == "Jy/sr":
        return surface_brightness_to_kelvin(values, scale=parsed.scale, freq_hz=freq_hz)
    if parsed.scale != 1.0:
        values = scale_by_unit(values, parsed.scale)
    return values
