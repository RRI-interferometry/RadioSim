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
import warnings
from dataclasses import dataclass
from fractions import Fraction
from importlib import import_module
from typing import Any, Literal

import numpy as np

from ..containers.constants import (
    UNIT_SCALE,
    ExactScale,
    flux_density_to_brightness_temp,
    rayleigh_jeans_kelvin_per_jansky,
)
from .backend_helpers import working_float_dtype

# astropy ships no type stubs: its units module enters as ``Any`` here.
u: Any = import_module("astropy.units")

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

    ``value_in_canonical = scale * value_in_original_unit``. ``exact_scale`` is
    that scale rebuilt exactly from astropy's unit definitions (powers of ten,
    sixtieths and pi); ``scale`` is it rounded once to float64.
    """

    original: str
    kind: BrightnessUnitKind
    exact_scale: ExactScale

    @property
    def scale(self) -> float:
        """The scale rounded once to float64."""
        return self.exact_scale.value

    @property
    def is_flux_unit(self) -> bool:
        """True for the Jy-based kinds (anything but Kelvin)."""
        return self.kind != "K"


def _accepted_units_text(allowed: tuple[BrightnessUnitKind, ...]) -> str:
    parts: list[str] = []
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


def _rational_and_pi_power(value: float) -> tuple[Fraction, int] | None:
    """Recover the exact number behind a scale astropy stores as a float.

    Astropy defines its units with decimal literals (``1e-26``, ``0.001``),
    sixtieths (``1/60``) and ``pi`` (``pi/180``) and keeps each as a float. The
    number is recovered as the short decimal the float prints as, else the
    fraction, alone or times ``pi`` or divided by ``pi``, with the smallest
    denominator (at most 10**6) that rounds to it. A float that is none of these
    is left to the caller.
    """
    if not (math.isfinite(value) and value > 0):
        return None
    text = repr(value)
    if len(re.sub(r"e.*$|^0\.0*|\.", "", text).lstrip("0")) <= 12:
        return Fraction(text), 0
    found: list[tuple[int, Fraction, int]] = []
    for pi_power in (0, 1, -1):
        quotient = Fraction(value) / ExactScale(Fraction(1), pi_power).exact_value()
        candidate = quotient.limit_denominator(10**6)
        if ExactScale(candidate, pi_power).value == value:
            found.append((candidate.denominator, candidate, pi_power))
    if not found:
        return None
    _, rational, pi_power = min(found, key=lambda item: item[0])
    return rational, pi_power


def _expand_unit(unit: Any) -> tuple[Fraction, int, dict[str, Fraction]] | None:
    """A unit as ``rational * pi**k`` times powers of astropy's irreducible units."""
    if isinstance(unit, u.IrreducibleUnit):
        return Fraction(1), 0, {unit.name: Fraction(1)}
    if isinstance(unit, u.CompositeUnit):
        unit_scale: Any = unit.scale
        recovered = _rational_and_pi_power(float(unit_scale))
        if recovered is None:
            return None
        rational, pi_power = recovered
        bases: dict[str, Fraction] = {}
        for base, power in zip(unit.bases, unit.powers, strict=True):
            exponent = Fraction(power)
            if exponent.denominator != 1:
                return None
            expanded = _expand_unit(base)
            if expanded is None:
                return None
            base_rational, base_pi_power, base_bases = expanded
            rational *= base_rational ** int(exponent)
            pi_power += base_pi_power * int(exponent)
            for name, base_exponent in base_bases.items():
                bases[name] = bases.get(name, Fraction(0)) + base_exponent * exponent
        return rational, pi_power, {n: e for n, e in bases.items() if e != 0}
    represents = getattr(unit, "represents", None)
    if represents is None or represents is unit:
        return None
    return _expand_unit(represents)


def _exact_unit_ratio(unit: Any, target: Any) -> ExactScale:
    """``unit`` in ``target``, exact where astropy's definitions allow it.

    Falls back to astropy's own float when a unit cannot be expanded (a
    fractional power, a scale that is no short decimal, sixtieth or multiple of
    pi) or when the expansion disagrees with astropy by more than 4 ulp. The
    second case warns: the unit then loses the 1.5 ulp bound of the
    Rayleigh-Jeans conversion.
    """
    astropy_value = float(unit.to(target))
    expanded, expanded_target = _expand_unit(unit), _expand_unit(target)
    if expanded is not None and expanded_target is not None:
        rational, pi_power, bases = expanded
        target_rational, target_pi_power, target_bases = expanded_target
        if bases == target_bases:
            exact = ExactScale(rational / target_rational, pi_power - target_pi_power)
            if abs(exact.value - astropy_value) <= 4 * math.ulp(astropy_value):
                return exact
            warnings.warn(
                f"The scale of {unit} in {target} rebuilt from astropy's unit "
                f"definitions ({exact.value!r}) disagrees with astropy's own "
                f"value ({astropy_value!r}) by more than 4 ulp; astropy's value "
                "is used, so conversions in this unit are not held to 1.5 ulp.",
                UserWarning,
                stacklevel=2,
            )
    return ExactScale(Fraction(astropy_value))


def _is_linear_unit(unit: object) -> bool:
    """True for a unit that scales a quantity (``mK``), not a function unit.

    ``u.Unit("dex(K)")`` returns a logarithmic unit and ``u.Unit("(K, mK)")``
    a structured one; neither is a :class:`~astropy.units.UnitBase`, whatever
    astropy's annotations say.
    """
    return isinstance(unit, u.UnitBase)


def _classify_astropy_unit(
    unit: Any, allowed: tuple[BrightnessUnitKind, ...]
) -> tuple[BrightnessUnitKind, ExactScale] | None:
    for kind in allowed:
        target = _canonical_unit(kind)
        if unit.is_equivalent(target):
            return kind, _exact_unit_ratio(unit, target)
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
        return ParsedBrightnessUnit(original=original, kind=kind, exact_scale=scale)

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
        return ParsedBrightnessUnit(
            original=original, kind=table_kind, exact_scale=UNIT_SCALE
        )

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
    return ParsedBrightnessUnit(original=original, kind=kind, exact_scale=scale)


def healpix_flux_row_to_brightness_temp(
    hp_map: np.ndarray,
    *,
    freq_hz: float,
    omega_pixel: float,
    is_stokes_i: bool,
    is_flux_unit: bool,
    brightness_conversion: str,
    scale: ExactScale = UNIT_SCALE,
) -> np.ndarray:
    """Convert one HEALPix-projected FITS Stokes row to brightness temperature.

    A kelvin row passes through unchanged. A surface-brightness row, in
    ``scale`` Jy/sr per stored value, is converted per pixel: Stokes I with
    ``brightness_conversion`` and Stokes Q/U/V always with the linear
    Rayleigh-Jeans law. Rayleigh-Jeans multiplies by
    :func:`rayleigh_jeans_kelvin_per_jansky` at a solid angle of 1 sr, the
    factor shared with every other Rayleigh-Jeans conversion; it is linear and
    sign-preserving, so negative pixels (interferometric or mean-subtracted
    images) keep their sign. Under ``"planck"`` an exactly-zero pixel maps to
    0 K and a negative or non-finite pixel raises ``ValueError``; nothing is
    zeroed silently.
    """
    if not is_flux_unit:
        return hp_map

    if is_stokes_i and brightness_conversion != "rayleigh-jeans":
        flux_map = hp_map * scale.value * omega_pixel
        return flux_density_to_brightness_temp(
            flux_map,
            freq_hz,
            omega_pixel,
            method=brightness_conversion,
            dtype=working_float_dtype(hp_map),
            zero_flux_is_empty=True,
        ).astype(hp_map.dtype, copy=False)

    factor = rayleigh_jeans_kelvin_per_jansky(
        freq_hz, 1.0, dtype=hp_map.dtype, scale=scale
    )
    return (hp_map * factor).astype(hp_map.dtype, copy=False)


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
    scale: ExactScale,
    freq_hz: float | np.ndarray,
) -> np.ndarray:
    """Convert skyh5 HEALPix surface brightness to Rayleigh-Jeans Kelvin.

    This is the only ``Jy/sr`` conversion of the skyh5 loaders
    (``pyradiosky_file`` and ``skyh5_multifile``): it multiplies by
    :func:`rayleigh_jeans_kelvin_per_jansky` at a solid angle of 1 sr, the factor
    shared with every other Rayleigh-Jeans conversion.

    Parameters
    ----------
    values : np.ndarray
        Stokes values in the stored unit.
    scale : ExactScale
        Jy/sr per stored unit (:attr:`ParsedBrightnessUnit.exact_scale`).
    freq_hz : float or np.ndarray
        Frequency in Hz, finite and positive, broadcastable against ``values``.

    Returns
    -------
    np.ndarray
        Rayleigh-Jeans brightness temperature in K, float64.
    """
    factors = rayleigh_jeans_kelvin_per_jansky(
        freq_hz, 1.0, dtype=np.float64, scale=scale
    )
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
        return surface_brightness_to_kelvin(
            values, scale=parsed.exact_scale, freq_hz=freq_hz
        )
    if parsed.scale != 1.0:
        values = scale_by_unit(values, parsed.scale)
    return values
