"""Linear polarization of a catalogue load (``linear_polarization``).

A catalogue that publishes a linearly polarized flux density and its position
angle (registry ``polarization``: NVSS) loads them as Stokes Q and U or not at
all: ``linear_polarization`` is required, with no default. ``catalogue`` gives
each row ``Q = P cos(2 chi)`` and ``U = P sin(2 chi)`` (IAU, ``chi`` from north
through east, turned to ICRS north with the position), and ``none`` loads every
row unpolarized.

The NVSS angle is ``atan(U / Q) / 2`` of the survey's own images (Battye et al.
2009), so the loaded Q and U have the signs of those images, taken as IAU.

The published NVSS flux density has its noise bias subtracted, so it is zero or
negative on a row without a detection; such a row, and one without a polarized
flux density, loads unpolarized. The published angle is the one at the survey
frequency and the catalogue gives no rotation measure, so the loaded Q and U
keep that angle at every frequency and scale with the row's Stokes I.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ...registry import LINEAR_POLARIZATION, CatalogPolarization

__all__ = [
    "linear_polarization_messages",
    "load_linear_polarization",
    "polarization_report",
    "resolve_linear_polarization",
]

#: Per-row case codes, carried through the load's filters in ``extras``.
_POLARIZED = 0
_NOT_DETECTED = 1
_BLANK = 2


def linear_polarization_messages(
    polarization: CatalogPolarization | None,
    options: Mapping[str, object],
    *,
    catalog: str,
) -> list[str]:
    """Why ``options`` do not state the polarization choice of a catalogue
    with ``polarization``; empty when they do."""
    value = options.get("linear_polarization")
    if polarization is None:
        if value is None:
            return []
        return [
            f"{catalog} publishes no linear polarization, so linear_polarization "
            "is refused"
        ]
    if value is None:
        return [
            "linear_polarization is required, with no default: give 'catalogue' "
            f"(Stokes Q and U from {polarization.flux_col} and "
            f"{polarization.angle_col}) or 'none' (every row unpolarized)"
        ]
    if value not in LINEAR_POLARIZATION:
        return [
            f"linear_polarization must be one of {list(LINEAR_POLARIZATION)}, "
            f"got {value!r}"
        ]
    return []


def resolve_linear_polarization(
    polarization: CatalogPolarization | None,
    linear_polarization: str | None,
    *,
    catalog: str,
) -> CatalogPolarization | None:
    """The columns a load reads its polarization from, or ``None`` (every row
    unpolarized). Raises for a missing or inapplicable choice."""
    messages = linear_polarization_messages(
        polarization, {"linear_polarization": linear_polarization}, catalog=catalog
    )
    if messages:
        raise ValueError(f"{catalog}: " + "; ".join(messages))
    return polarization if linear_polarization == "catalogue" else None


def load_linear_polarization(
    polarization: CatalogPolarization,
    *,
    flux_jy: np.ndarray,
    angle_deg: np.ndarray,
    north_rotation_deg: np.ndarray,
    catalog: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each row's Stokes Q and U (Jy, ICRS tangent basis) and its case code.

    ``flux_jy`` and ``angle_deg`` are the published polarized flux density and
    angle (NaN where blank); ``north_rotation_deg`` is the position angle, in
    ICRS, of the north the catalogue measures from. A row with a positive
    polarized flux density and no angle raises.
    """
    detected = np.isfinite(flux_jy) & (flux_jy > 0.0)
    no_angle = detected & ~np.isfinite(angle_deg)
    if np.any(no_angle):
        raise ValueError(
            f"{catalog}: {int(no_angle.sum()):,} row(s) have a positive "
            f"{polarization.flux_col} and a blank {polarization.angle_col}, so "
            "their Q and U are unknown (a blank angle is not read as 0 deg)"
        )
    twice = np.deg2rad(2.0 * (angle_deg + north_rotation_deg))
    stokes_q = np.where(detected, flux_jy * np.cos(twice), 0.0)
    stokes_u = np.where(detected, flux_jy * np.sin(twice), 0.0)
    case = np.full(len(flux_jy), _NOT_DETECTED, dtype=np.int8)
    case[detected] = _POLARIZED
    case[~np.isfinite(flux_jy)] = _BLANK
    return stokes_q, stokes_u, case


def polarization_report(
    polarization: CatalogPolarization,
    *,
    case: np.ndarray,
    stokes_i: np.ndarray,
    stokes_q: np.ndarray,
    stokes_u: np.ndarray,
    freq_mhz: float,
) -> str:
    """What the loaded rows' polarization is (no '; ' inside: the provenance
    notes are joined with it)."""
    polarized = int(np.count_nonzero(case == _POLARIZED))
    above = int(np.count_nonzero(np.hypot(stokes_q, stokes_u) > stokes_i))
    return (
        f"linear polarization: {polarized:,} of {case.size:,} rows polarized, "
        f"{int(np.count_nonzero(case == _NOT_DETECTED)):,} with a zero or "
        f"negative {polarization.flux_col} and "
        f"{int(np.count_nonzero(case == _BLANK)):,} with none loaded "
        f"unpolarized, {above:,} above their Stokes I, angles as measured at "
        f"{freq_mhz:g} MHz with no rotation measure"
    )
