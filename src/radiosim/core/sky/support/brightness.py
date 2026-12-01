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

import importlib
import re
from dataclasses import dataclass
from typing import Any, Literal

import astropy.units as u
import numpy as np

from ..containers.constants import (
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

    ``value_in_canonical = scale * value_in_original_unit``. ``astropy_unit``
    is the parsed :mod:`astropy.units` unit itself, for conversions that must
    apply the prefix exactly as astropy does.
    """

    original: str
    kind: BrightnessUnitKind
    scale: float
    astropy_unit: Any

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
        return ParsedBrightnessUnit(
            original=original, kind=kind, scale=scale, astropy_unit=unit
        )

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
            original=original,
            kind=table_kind,
            scale=1.0,
            astropy_unit=_canonical_unit(table_kind),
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

    classified = _classify_astropy_unit(parsed, candidate_kinds)
    if classified is None:
        raise _reject("is not a supported brightness unit")
    kind, scale = classified
    return ParsedBrightnessUnit(
        original=original, kind=kind, scale=scale, astropy_unit=parsed
    )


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


def surface_brightness_to_kelvin(
    values: np.ndarray,
    *,
    unit: Any,
    freq_hz: float | np.ndarray,
) -> np.ndarray:
    """Convert skyh5 HEALPix surface brightness to Rayleigh-Jeans Kelvin.

    This is the only ``Jy/sr`` conversion of the skyh5 loaders
    (``pyradiosky_file`` and ``skyh5_multifile``), so both return the same
    bits for the same file.

    Parameters
    ----------
    values : np.ndarray
        Stokes values expressed in ``unit``.
    unit : astropy unit
        A unit convertible to Jy/sr, with its prefix
        (:attr:`ParsedBrightnessUnit.astropy_unit`).
    freq_hz : float or np.ndarray
        Frequency in Hz, broadcastable against ``values``.

    Returns
    -------
    np.ndarray
        Rayleigh-Jeans brightness temperature in K.
    """
    # Route: pyradiosky's ``SkyModel.jansky_to_kelvin`` then ``to_value(K)``, in
    # its operation order: one factor per channel from ``jy_to_ksr``, multiplied
    # into the stored values, and only then the unit prefix, scaled by astropy
    # (whose scale differs from ``ParsedBrightnessUnit.scale`` in the last bit
    # for some prefixes). Bit-identity with pyradiosky, the reference reader for
    # skyh5, is what is kept here.
    #
    # It is not the more accurate route. Both routes use the same exact SI
    # (CODATA 2018) c and k_B and neither is correctly rounded. Against exact
    # rational arithmetic, for 100000 Jy/sr values (2000 frequencies in
    # 10 MHz - 100 GHz, 50 log-normal values of sigma 6 each), the error was at
    # most 5.6 ulp (mean 1.03, 30 % correctly rounded) here and at most 3.7 ulp
    # (mean 0.66, 46 %) for ``flux_density_to_brightness_temp``. Most of the
    # excess is in ``jy_to_ksr``, whose Hz -> GHz step and astropy unit scales
    # put up to 5.1 ulp on the factor.
    #
    # ``import_module`` keeps the untyped third-party module out of strict
    # type checking; pyradiosky is loaded only when a Jy/sr file needs it.
    jy_to_ksr: Any = importlib.import_module("pyradiosky.utils").jy_to_ksr
    kelvin_steradian_per_jansky = jy_to_ksr(freq_hz * u.Unit("Hz"))
    temperature = (values * unit) * kelvin_steradian_per_jansky
    return np.asarray(temperature.to_value(u.Unit("K")))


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
            values, unit=parsed.astropy_unit, freq_hz=freq_hz
        )
    if parsed.scale != 1.0:
        values = values * parsed.scale
    return values
