"""The spectral index of a catalogue load (``spectral_index``).

Every catalogue load states its spectral-index policy, with no default:

- ``catalogue``: the index the catalogue publishes (registry
  ``spectral_index.column``), on a catalogue that publishes one; a row without
  one takes the stated ``missing_spectral_index``.
- ``fixed``: every row at the stated ``fixed_spectral_index``.
- ``screened``: on a catalogue whose registry entry names the columns
  (``spectral_index.screening``, MALS DR2), a row's catalogue index is used
  only if it passes every stated criterion (``max_spectral_index_error``,
  ``min_signal_to_noise``, ``max_pointing_distance_arcmin``; at least one).
  Otherwise its fallback index (the spectral-window fit) is used if present,
  not flagged as a failed fit and, when an error criterion is stated, within
  it; otherwise the stated ``missing_spectral_index``.

There is no built-in index for any catalogue. A load reports how many rows
each rule decided, how many indices lie outside a plausible range, and, when
the simulated frequencies are known, the loaded total flux at the lowest of
them with its uncertainty from the index errors; the report is logged and
recorded in provenance ``notes``. Index errors are reported, not propagated
into the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...registry import SPECTRAL_INDEX_POLICIES, CatalogSpectralIndex

__all__ = [
    "INDEX_OPTIONS",
    "PLAUSIBLE_INDEX_RANGE",
    "IndexRule",
    "assign_indices",
    "index_option_messages",
    "index_report",
    "resolve_index_rule",
]

#: The index options, in signature order.
INDEX_OPTIONS = (
    "spectral_index",
    "fixed_spectral_index",
    "missing_spectral_index",
    "max_spectral_index_error",
    "min_signal_to_noise",
    "max_pointing_distance_arcmin",
)

#: The range the load report counts indices outside of (the audit verifier's
#: range for MALS DR2); a reporting range only: it decides no row's index.
PLAUSIBLE_INDEX_RANGE = (-2.5, 1.5)

#: Per-row codes of which rule set the index.
_CATALOGUE = 0
_FALLBACK = 1
_MISSING = 2
_FIXED = 3

_CRITERIA = (
    "max_spectral_index_error",
    "min_signal_to_noise",
    "max_pointing_distance_arcmin",
)


@dataclass(frozen=True)
class IndexRule:
    """The stated spectral-index choices of one load."""

    policy: str
    fixed: float | None
    missing: float | None
    max_error: float | None
    min_snr: float | None
    max_distance_arcmin: float | None
    index: CatalogSpectralIndex | None
    #: Whether the index errors are read for the report (they are only used
    #: when it has a simulated frequency to extrapolate to).
    with_errors: bool = False

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column the rule reads."""
        if self.policy == "fixed" or self.index is None:
            return ()
        cols = [self.index.column]
        if self.index.error_col is not None and (
            self.with_errors
            or (self.policy == "screened" and self.max_error is not None)
        ):
            cols.append(self.index.error_col)
        screening = self.index.screening
        if self.policy == "screened" and screening is not None:
            cols.extend([screening.fallback_col, screening.fallback_error_col])
            if self.min_snr is not None:
                cols.extend([screening.peak_col, screening.noise_col])
            if self.max_distance_arcmin is not None:
                cols.append(screening.distance_col)
        return tuple(dict.fromkeys(cols))

    def settings(self) -> list[str]:
        """The provenance settings that name the rule's choices."""
        out = [f"spectral_index={self.policy}"]
        if self.fixed is not None:
            out.append(f"fixed_spectral_index={self.fixed:g}")
        if self.missing is not None:
            out.append(f"missing_spectral_index={self.missing:g}")
        for name, value in zip(
            _CRITERIA,
            (self.max_error, self.min_snr, self.max_distance_arcmin),
            strict=True,
        ):
            if value is not None:
                out.append(f"{name}={value:g}")
        return out


def _finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return bool(np.isfinite(float(value)))


def index_option_messages(
    index: CatalogSpectralIndex | None,
    options: Mapping[str, object],
    *,
    catalog: str,
) -> list[str]:
    """Why ``options`` do not state the spectral-index choices of a catalogue
    whose index columns are ``index``; empty when they do."""
    policy = options.get("spectral_index")
    fixed = options.get("fixed_spectral_index")
    missing = options.get("missing_spectral_index")
    if policy is None:
        offered = ["'fixed'"] if index is None else ["'catalogue'", "'fixed'"]
        if index is not None and index.screening is not None:
            offered.append("'screened'")
        return [
            "spectral_index is required, with no default: give " + " or ".join(offered)
        ]
    if policy not in SPECTRAL_INDEX_POLICIES:
        return [
            f"spectral_index must be one of {list(SPECTRAL_INDEX_POLICIES)}, "
            f"got {policy!r}"
        ]
    messages: list[str] = []
    if policy != "fixed" and index is None:
        messages.append(
            f"{catalog} publishes no spectral index, so spectral_index "
            f"{policy!r} is refused: give 'fixed' with fixed_spectral_index"
        )
    if policy == "screened" and index is not None and index.screening is None:
        messages.append(
            f"{catalog} publishes no columns to screen its index by, so "
            "spectral_index 'screened' is refused"
        )
    if policy == "fixed":
        if fixed is None:
            messages.append(
                "fixed_spectral_index is required, with no default, under "
                "spectral_index 'fixed'"
            )
        elif not _finite(fixed):
            messages.append(f"fixed_spectral_index must be finite, got {fixed!r}")
    elif fixed is not None:
        messages.append("fixed_spectral_index applies only to spectral_index 'fixed'")
    if policy in ("catalogue", "screened") and index is not None:
        if missing is None:
            messages.append(
                "missing_spectral_index is required, with no default: the "
                "index of a row the catalogue (or the screening) leaves without one"
            )
        elif not _finite(missing):
            messages.append(f"missing_spectral_index must be finite, got {missing!r}")
    elif missing is not None:
        messages.append(
            "missing_spectral_index applies only to spectral_index 'catalogue' "
            "or 'screened' on a catalogue that publishes an index"
        )
    criteria = {name: options.get(name) for name in _CRITERIA}
    stated = {name: value for name, value in criteria.items() if value is not None}
    if policy == "screened" and index is not None and index.screening is not None:
        if not stated:
            messages.append(
                "spectral_index 'screened' needs at least one criterion: "
                + ", ".join(_CRITERIA)
            )
        for name, value in stated.items():
            if not _finite(value) or float(value) < 0.0:  # type: ignore[arg-type]
                messages.append(f"{name} must be a finite number >= 0, got {value!r}")
    else:
        for name in stated:
            messages.append(f"{name} applies only to spectral_index 'screened'")
    return messages


def resolve_index_rule(
    index: CatalogSpectralIndex | None,
    *,
    catalog: str,
    options: Mapping[str, object],
    with_errors: bool = False,
) -> IndexRule:
    """The spectral-index rule of a load; raises ``ValueError`` naming each
    missing or inapplicable choice. ``with_errors`` reads the index errors
    for the report (when it has a simulated frequency)."""
    messages = index_option_messages(index, options, catalog=catalog)
    if messages:
        raise ValueError(f"{catalog}: " + "; ".join(messages))

    def number(name: str) -> float | None:
        value = options.get(name)
        return None if value is None else float(value)  # type: ignore[arg-type]

    return IndexRule(
        policy=str(options["spectral_index"]),
        fixed=number("fixed_spectral_index"),
        missing=number("missing_spectral_index"),
        max_error=number("max_spectral_index_error"),
        min_snr=number("min_signal_to_noise"),
        max_distance_arcmin=number("max_pointing_distance_arcmin"),
        index=index,
        with_errors=with_errors,
    )


def assign_indices(
    rule: IndexRule, columns: Mapping[str, np.ndarray], n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each row's index, the code of the rule that set it, and its error (NaN
    where none is known).

    ``columns`` maps each column ``rule`` reads to float64 values (NaN where
    blank).
    """
    if rule.policy == "fixed" or rule.index is None:
        assert rule.fixed is not None
        return (
            np.full(n, rule.fixed, dtype=np.float64),
            np.full(n, _FIXED, dtype=np.int8),
            np.full(n, np.nan, dtype=np.float64),
        )
    assert rule.missing is not None
    index = rule.index
    value = np.asarray(columns[index.column], dtype=np.float64)
    error = (
        np.asarray(columns[index.error_col], dtype=np.float64)
        if index.error_col is not None and index.error_col in columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    use = np.isfinite(value)
    if rule.policy == "screened":
        screening = index.screening
        assert screening is not None
        if rule.max_error is not None:
            use &= np.isfinite(error) & (error <= rule.max_error)
        if rule.min_snr is not None:
            peak = np.asarray(columns[screening.peak_col], dtype=np.float64)
            noise = np.asarray(columns[screening.noise_col], dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                snr = peak / noise
            use &= np.isfinite(snr) & (noise > 0.0) & (snr >= rule.min_snr)
        if rule.max_distance_arcmin is not None:
            distance = np.asarray(columns[screening.distance_col], dtype=np.float64)
            use &= np.isfinite(distance) & (distance <= rule.max_distance_arcmin)
    alpha = np.full(n, rule.missing, dtype=np.float64)
    code = np.full(n, _MISSING, dtype=np.int8)
    sigma = np.full(n, np.nan, dtype=np.float64)
    alpha[use] = value[use]
    code[use] = _CATALOGUE
    sigma[use] = error[use]
    if rule.policy == "screened":
        screening = index.screening
        assert screening is not None
        fit = np.asarray(columns[screening.fallback_col], dtype=np.float64)
        fit_error = np.asarray(columns[screening.fallback_error_col], dtype=np.float64)
        fallback = (
            ~use
            & np.isfinite(fit)
            & np.isfinite(fit_error)
            & (fit_error != screening.failed_fit_error)
            & (fit_error >= 0.0)
        )
        if rule.max_error is not None:
            fallback &= fit_error <= rule.max_error
        alpha[fallback] = fit[fallback]
        code[fallback] = _FALLBACK
        sigma[fallback] = fit_error[fallback]
    return alpha, code, sigma


def index_report(
    rule: IndexRule,
    *,
    alpha: np.ndarray,
    code: np.ndarray,
    sigma: np.ndarray,
    flux_jy: np.ndarray,
    ref_freq_hz: np.ndarray,
    report_frequencies_hz: Any,
) -> str:
    """How the loaded rows' indices were set and what they do to the flux at
    the lowest simulated frequency (no '; ' inside: the provenance notes are
    joined with it)."""
    n = int(alpha.size)
    if rule.policy == "fixed":
        parts = [f"spectral index: all {n:,} rows at the fixed {rule.fixed:g}"]
    else:
        assert rule.index is not None
        counts = [
            f"{int(np.count_nonzero(code == _CATALOGUE)):,} from {rule.index.column}"
        ]
        if rule.policy == "screened":
            screening = rule.index.screening
            assert screening is not None
            counts.append(
                f"{int(np.count_nonzero(code == _FALLBACK)):,} from "
                f"{screening.fallback_col}"
            )
        counts.append(
            f"{int(np.count_nonzero(code == _MISSING)):,} at the stated missing "
            f"index {rule.missing:g}"
        )
        parts = [f"spectral index of {n:,} rows: " + ", ".join(counts)]
    low, high = PLAUSIBLE_INDEX_RANGE
    outside = int(np.count_nonzero((alpha < low) | (alpha > high)))
    parts.append(f"{outside:,} indices outside {low:g} to {high:+g}")
    freqs = (
        None
        if report_frequencies_hz is None
        else np.asarray(report_frequencies_hz, dtype=np.float64).ravel()
    )
    if freqs is None or freqs.size == 0 or n == 0:
        parts.append("no simulated frequency given, so no extrapolated total")
        return ", ".join(parts)
    nu = float(np.min(freqs))
    ratio = nu / np.asarray(ref_freq_hz, dtype=np.float64)
    scaled = np.asarray(flux_jy, dtype=np.float64) * ratio**alpha
    known = np.isfinite(sigma)
    # d(S ratio**alpha)/d(alpha) = S ratio**alpha ln(ratio); errors taken as
    # independent between rows.
    spread = float(
        np.sqrt(np.sum((scaled[known] * np.log(ratio[known]) * sigma[known]) ** 2))
    )
    lo, hi = float(np.min(ratio)), float(np.max(ratio))
    factor = (
        f"{lo:.4g}"
        if np.isclose(lo, hi, rtol=1e-12, atol=0)
        else f"{lo:.4g} to {hi:.4g}"
    )
    parts.append(
        f"at the lowest simulated frequency {nu / 1e6:.6g} MHz (a factor {factor} "
        f"of the rows' reference frequency) the loaded total is "
        f"{float(np.sum(scaled)):.6g} Jy against {float(np.sum(flux_jy)):.6g} Jy "
        f"at the reference, +/- {spread:.3g} Jy (1 sigma) from the index errors "
        f"of {int(np.count_nonzero(known)):,} rows ({n - int(np.count_nonzero(known)):,} "
        "without an index error not included)"
    )
    return ", ".join(parts)
