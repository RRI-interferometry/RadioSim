"""Gaussian source sizes of a catalogue load (``source_sizes``).

A catalogue with size columns (registry ``sizes``) loads intrinsic sizes or
none: ``source_sizes`` is required, with no default. ``intrinsic`` loads each
row's beam-deconvolved FWHM axes and position angle, as the point-source
container and the solver read them; ``none`` loads every row as a point.

Two catalogues need a further stated choice under ``intrinsic``:

- NVSS gives many axes only as upper limits (flag ``<``);
  ``size_upper_limits`` loads such an axis as 0, half the limit, or the limit.
  A row whose axes are both limits has no position angle (on CfA, every one
  of the 572 such rows of 668 in a 2 deg cone at (150, +2), 2026-12-03):
  under ``zero`` it is a point, and under ``half`` or ``limit`` a circle
  whose diameter is that share of its minor-axis limit (the owner's choice).
  Should a row with two limits have a position angle, ``half`` and ``limit``
  need ``limit_sizes_with_angle``: ``point`` (two limits measure no size) or
  ``ellipse`` (the scaled limits at that angle). Under ``zero`` such a row is
  a point either way, so the choice is refused there.
- TGSS sizes include the restoring beam. ``resolved_test`` judges each row
  resolved or not (``size_errors`` with a stated ``resolved_error_multiple``,
  or the survey paper's ``flux_ratio`` test); a resolved row loads its
  deconvolved axes and an unresolved row loads as a point. The beam is a 25
  arcsec circle only north of the GMRT latitude. South of it the beam is
  larger and set by the mosaic centre's declination, which the table does
  not give (it names each row's ``Mosaic`` only): a row judged unresolved
  against the circle is a point there too, and a load is refused only when a
  row south of it would be deconvolved.

A Gaussian row whose axes differ needs a position angle: one the catalogue
leaves blank is refused, never read as 0 degrees. A row whose loaded minor
axis exceeds its major axis is the same ellipse with the axes swapped and the
position angle turned by 90 degrees, and loads that way. The choices and the
count of rows each one decided are recorded in provenance ``notes``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...registry import (
    RESOLVED_TESTS,
    SIZE_UPPER_LIMIT_RULES,
    SOURCE_SIZES,
    CatalogSizes,
)

__all__ = [
    "LoadedSizes",
    "SizeRule",
    "finish_sizes",
    "load_sizes",
    "resolve_size_rule",
    "size_option_messages",
]

#: Per-row case codes, carried through the load's filters in ``extras``.
_POINT = 0
_GAUSSIAN = 1
_UNRESOLVED = 2  # judged unresolved by the resolved test: a point
_RESOLVED_NOT_ABOVE_BEAM = 3  # judged resolved, fitted major axis not above beam
#: Both axes only upper limits and no position angle, under ``half`` or
#: ``limit``: a circle whose diameter is that share of the minor-axis limit
#: (owner's answer to R4-1, 2026-12-03).
_LIMIT_CIRCLE = 4

#: Both axes only upper limits, with a position angle: a point
#: (``limit_sizes_with_angle='point'``, or two limits of 0) or an ellipse.
_LIMITS_AS_POINT = 5
_LIMITS_AS_ELLIPSE = 6

#: ``limit_sizes_with_angle``: how a row whose axes are both upper limits but
#: which has a position angle loads.
LIMIT_SIZES_WITH_ANGLE = ("point", "ellipse")

#: How ``size_upper_limits`` scales an axis that is only an upper limit.
_LIMIT_FACTOR = {"zero": 0.0, "half": 0.5, "limit": 1.0}


@dataclass(frozen=True)
class SizeRule:
    """The stated size choices of one load of a catalogue with sizes."""

    sizes: CatalogSizes
    upper_limits: str | None
    limits_with_angle: str | None
    resolved_test: str | None
    error_multiple: float | None

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column the rule reads."""
        sizes = self.sizes
        cols = [sizes.major_col, sizes.minor_col, sizes.pa_col]
        if sizes.major_limit_col is not None and sizes.minor_limit_col is not None:
            cols.extend([sizes.major_limit_col, sizes.minor_limit_col])
        beam = sizes.beam_convolved
        if beam is not None:
            if self.resolved_test == "size_errors":
                cols.append(beam.major_error_col)
            else:
                cols.extend([beam.total_col, beam.peak_col, beam.noise_col])
        return tuple(cols)

    def settings(self) -> list[str]:
        """The provenance settings that name the rule's choices."""
        out = ["source_sizes=intrinsic"]
        if self.upper_limits is not None:
            out.append(f"size_upper_limits={self.upper_limits}")
        if self.limits_with_angle is not None:
            out.append(f"limit_sizes_with_angle={self.limits_with_angle}")
        if self.resolved_test is not None:
            out.append(f"resolved_test={self.resolved_test}")
        if self.error_multiple is not None:
            out.append(f"resolved_error_multiple={self.error_multiple:g}")
        return out


def size_option_messages(
    sizes: CatalogSizes | None, options: Mapping[str, object], *, catalog: str
) -> list[str]:
    """Why ``options`` do not state the size choices of a catalogue with
    ``sizes`` (each missing choice, and each one given where it does not
    apply); empty when they do."""
    source_sizes = options.get("source_sizes")
    upper = options.get("size_upper_limits")
    with_angle = options.get("limit_sizes_with_angle")
    test = options.get("resolved_test")
    multiple = options.get("resolved_error_multiple")
    messages: list[str] = []
    if sizes is None:
        for name in (
            "source_sizes",
            "size_upper_limits",
            "limit_sizes_with_angle",
            "resolved_test",
            "resolved_error_multiple",
        ):
            if options.get(name) is not None:
                messages.append(f"{catalog} has no size columns, so {name} is refused")
        return messages
    if source_sizes is None:
        return [
            "source_sizes is required, with no default: give 'intrinsic' "
            "(beam-deconvolved Gaussian sizes) or 'none' (every row a point)"
        ]
    if source_sizes not in SOURCE_SIZES:
        return [
            f"source_sizes must be one of {list(SOURCE_SIZES)}, got {source_sizes!r}"
        ]
    intrinsic = source_sizes == "intrinsic"
    if sizes.has_upper_limits:
        if intrinsic and upper is None:
            messages.append(
                "size_upper_limits is required, with no default, under "
                "source_sizes 'intrinsic': give 'zero', 'half' or 'limit' (how "
                "an axis the catalogue gives only as an upper limit loads)"
            )
        elif upper is not None and not intrinsic:
            messages.append(
                "size_upper_limits applies only to source_sizes 'intrinsic'"
            )
        elif upper is not None and upper not in SIZE_UPPER_LIMIT_RULES:
            messages.append(
                f"size_upper_limits must be one of {list(SIZE_UPPER_LIMIT_RULES)}, "
                f"got {upper!r}"
            )
        if with_angle is None:
            if intrinsic and upper in ("half", "limit"):
                messages.append(
                    "limit_sizes_with_angle is required, with no default, under "
                    "size_upper_limits 'half' or 'limit': give 'point' or "
                    "'ellipse' (how a row loads whose axes are both upper limits "
                    "but which has a position angle)"
                )
        elif not intrinsic or upper not in ("half", "limit"):
            messages.append(
                "limit_sizes_with_angle applies only to size_upper_limits 'half' "
                "or 'limit'"
            )
        elif with_angle not in LIMIT_SIZES_WITH_ANGLE:
            messages.append(
                f"limit_sizes_with_angle must be one of "
                f"{list(LIMIT_SIZES_WITH_ANGLE)}, got {with_angle!r}"
            )
    else:
        for name in ("size_upper_limits", "limit_sizes_with_angle"):
            if options.get(name) is not None:
                messages.append(
                    f"{catalog} flags no upper-limit axes, so {name} is refused"
                )
    if sizes.beam_convolved is not None:
        if intrinsic and test is None:
            messages.append(
                "resolved_test is required, with no default, under source_sizes "
                "'intrinsic': give 'size_errors' (the fitted major axis exceeds "
                "the beam by more than resolved_error_multiple times its error) "
                "or 'flux_ratio' (Intema et al. 2017, Eq. 3)"
            )
        elif test is not None and not intrinsic:
            messages.append("resolved_test applies only to source_sizes 'intrinsic'")
        elif test is not None and test not in RESOLVED_TESTS:
            messages.append(
                f"resolved_test must be one of {list(RESOLVED_TESTS)}, got {test!r}"
            )
        if test == "size_errors" and intrinsic and multiple is None:
            messages.append(
                "resolved_error_multiple is required, with no default, under "
                "resolved_test 'size_errors': the multiple of the major axis "
                "error by which a resolved row's fitted axis exceeds the beam"
            )
        elif multiple is not None and test != "size_errors":
            messages.append(
                "resolved_error_multiple applies only to resolved_test 'size_errors'"
            )
        elif multiple is not None and not _positive_finite(multiple):
            messages.append(
                "resolved_error_multiple must be a finite positive number, got "
                f"{multiple!r}"
            )
    else:
        for name in ("resolved_test", "resolved_error_multiple"):
            if options.get(name) is not None:
                messages.append(
                    f"{catalog} sizes are already deconvolved, so {name} is refused"
                )
    return messages


def _positive_finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return bool(np.isfinite(float(value)) and float(value) > 0.0)


def resolve_size_rule(
    sizes: CatalogSizes | None,
    *,
    catalog: str,
    source_sizes: str | None,
    size_upper_limits: str | None,
    limit_sizes_with_angle: str | None = None,
    resolved_test: str | None,
    resolved_error_multiple: float | None,
) -> SizeRule | None:
    """The size rule of a load, or ``None`` (every row a point).

    Raises ``ValueError`` naming each missing or inapplicable choice.
    """
    options: dict[str, Any] = {
        "source_sizes": source_sizes,
        "size_upper_limits": size_upper_limits,
        "limit_sizes_with_angle": limit_sizes_with_angle,
        "resolved_test": resolved_test,
        "resolved_error_multiple": resolved_error_multiple,
    }
    messages = size_option_messages(sizes, options, catalog=catalog)
    if messages:
        raise ValueError(f"{catalog}: " + "; ".join(messages))
    if sizes is None or source_sizes == "none":
        return None
    return SizeRule(
        sizes=sizes,
        upper_limits=size_upper_limits,
        limits_with_angle=limit_sizes_with_angle,
        resolved_test=resolved_test,
        error_multiple=(
            None if resolved_error_multiple is None else float(resolved_error_multiple)
        ),
    )


@dataclass(frozen=True)
class LoadedSizes:
    """Per-row sizes before the load's filters: FWHM axes in arcsec, the
    position angle in degrees (NaN where the catalogue leaves it blank), and
    each row's case code; ``limit_major`` / ``limit_minor`` mark axes the
    catalogue gives only as upper limits."""

    major: np.ndarray
    minor: np.ndarray
    pa: np.ndarray
    case: np.ndarray
    limit_major: np.ndarray
    limit_minor: np.ndarray


def load_sizes(
    rule: SizeRule,
    columns: Mapping[str, np.ndarray],
    flags: Mapping[str, np.ndarray],
    *,
    catalog: str,
) -> LoadedSizes:
    """Each row's intrinsic size under ``rule``.

    ``columns`` maps each numeric column ``rule`` reads to float64 values
    (NaN where blank); ``flags`` maps each upper-limit flag column to a bool
    array (True where the axis is only an upper limit).
    """
    sizes = rule.sizes
    major = np.asarray(columns[sizes.major_col], dtype=np.float64).copy()
    minor = np.asarray(columns[sizes.minor_col], dtype=np.float64).copy()
    pa = np.asarray(columns[sizes.pa_col], dtype=np.float64).copy()
    n = major.shape[0]
    limit_major = np.zeros(n, dtype=np.bool_)
    limit_minor = np.zeros(n, dtype=np.bool_)
    if sizes.major_limit_col is not None and sizes.minor_limit_col is not None:
        limit_major = np.asarray(flags[sizes.major_limit_col], dtype=np.bool_)
        limit_minor = np.asarray(flags[sizes.minor_limit_col], dtype=np.bool_)
    for name, axis in (("major", major), ("minor", minor)):
        bad = ~np.isfinite(axis) | (axis < 0.0)
        if np.any(bad):
            raise ValueError(
                f"{catalog}: {int(bad.sum()):,} row(s) have a blank or negative "
                f"{name} axis, so their size is unknown"
            )
    beam = sizes.beam_convolved
    if beam is None:
        factor = _LIMIT_FACTOR[rule.upper_limits] if rule.upper_limits else 1.0
        # Both axes upper limits and no orientation: under ``half`` or
        # ``limit`` the row is a circle at that share of the minor-axis limit,
        # since two different limits with no angle make no ellipse.
        both = limit_major & limit_minor & (factor > 0.0)
        circle = both & ~np.isfinite(pa)
        # Both axes upper limits and an orientation: the stated choice.
        oriented = both & np.isfinite(pa)
        if rule.limits_with_angle == "point":
            major = np.where(oriented, 0.0, major)
            minor = np.where(oriented, 0.0, minor)
            pa = np.where(oriented, 0.0, pa)
        major = np.where(limit_major, factor * major, major)
        minor = np.where(limit_minor, factor * minor, minor)
        major = np.where(circle, minor, major)
        case = np.where(major > 0.0, _GAUSSIAN, _POINT).astype(np.int8)
        # A minor-axis limit of 0 makes a 0 x 0 circle: that row is a point.
        case[circle & (major > 0.0)] = _LIMIT_CIRCLE
        case[oriented] = np.where(
            np.maximum(major, minor)[oriented] > 0.0,
            _LIMITS_AS_ELLIPSE,
            _LIMITS_AS_POINT,
        )
        return LoadedSizes(major, minor, pa, case, limit_major, limit_minor)

    b = beam.beam_arcsec
    if rule.resolved_test == "size_errors":
        error = np.asarray(columns[beam.major_error_col], dtype=np.float64)
        if not np.all(np.isfinite(error) & (error >= 0.0)):
            raise ValueError(
                f"{catalog}: a row has no {beam.major_error_col} value, so the "
                "size_errors test cannot judge it"
            )
        assert rule.error_multiple is not None
        resolved = major - b > rule.error_multiple * error
    else:
        total = np.asarray(columns[beam.total_col], dtype=np.float64)
        peak = np.asarray(columns[beam.peak_col], dtype=np.float64)
        noise = np.asarray(columns[beam.noise_col], dtype=np.float64)
        usable = (
            np.isfinite(total)
            & np.isfinite(peak)
            & np.isfinite(noise)
            & (peak > 0.0)
            & (noise > 0.0)
        )
        if not np.all(usable):
            raise ValueError(
                f"{catalog}: {int((~usable).sum()):,} row(s) lack a finite "
                f"{beam.total_col}, a positive {beam.peak_col} or a positive "
                f"{beam.noise_col}, so the flux_ratio test cannot judge them"
            )
        snr = peak / noise
        sigma = np.sqrt(
            beam.ratio_floor**2 + (beam.snr_coefficient * snr**beam.snr_exponent) ** 2
        )
        resolved = total / peak > beam.ratio_centre + 2.0 * sigma
    deconvolved_major = np.sqrt(np.maximum(major**2 - b**2, 0.0))
    deconvolved_minor = np.sqrt(np.maximum(minor**2 - b**2, 0.0))
    gaussian = resolved & (deconvolved_major > 0.0)
    case = np.full(n, _UNRESOLVED, dtype=np.int8)
    case[gaussian] = _GAUSSIAN
    case[resolved & ~gaussian] = _RESOLVED_NOT_ABOVE_BEAM
    return LoadedSizes(
        np.where(gaussian, deconvolved_major, 0.0),
        np.where(gaussian, deconvolved_minor, 0.0),
        pa,
        case,
        limit_major,
        limit_minor,
    )


def finish_sizes(
    rule: SizeRule,
    *,
    catalog: str,
    dec_deg: np.ndarray,
    major: np.ndarray,
    minor: np.ndarray,
    pa: np.ndarray,
    case: np.ndarray,
    limit_major: np.ndarray,
    limit_minor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """The loaded rows' final axes and position angles, and the load report.

    Raises for a row south of the beam's declination bound that would be
    deconvolved (judged resolved, fitted major axis above the circle), and for a Gaussian row whose axes differ and whose
    position angle is blank.
    """
    major = np.asarray(major, dtype=np.float64)
    minor = np.asarray(minor, dtype=np.float64)
    pa = np.asarray(pa, dtype=np.float64)
    beam = rule.sizes.beam_convolved
    if beam is not None:
        # South of the bound the beam is never smaller than the circle, so a
        # row judged unresolved against the circle, or whose fitted major axis
        # is not above it, is a point under the true beam too. Only a row that
        # would be deconvolved needs the true beam.
        south = (np.asarray(dec_deg, dtype=np.float64) < beam.min_dec_deg) & (
            np.asarray(case) == _GAUSSIAN
        )
        if np.any(south):
            raise ValueError(
                f"{catalog}: {int(south.sum()):,} loaded row(s) south of "
                f"declination {beam.min_dec_deg:.4f} deg are judged resolved "
                "against the 25 arcsec circle and would be deconvolved, but "
                "there the restoring beam is elongated by a factor set by the "
                "mosaic centre's declination: the table names each row's mosaic "
                "(Mosaic) but not where its centre lies, so the beam is unknown. "
                "Load them with source_sizes 'none', or choose a region north "
                "of that declination."
            )
    swap = minor > major
    major, minor = np.where(swap, minor, major), np.where(swap, major, minor)
    pa = np.where(swap, pa + 90.0, pa)
    elliptical = (major > 0.0) & (major != minor)
    no_pa = elliptical & ~np.isfinite(pa)
    if np.any(no_pa):
        raise ValueError(
            f"{catalog}: {int(no_pa.sum()):,} Gaussian row(s) with unequal axes "
            f"have a blank {rule.sizes.pa_col}, so their orientation is unknown "
            "(a blank position angle is not read as 0 deg)"
        )
    # A point or a circle has no orientation: its blank angle loads as 0.
    pa = np.where(np.isfinite(pa), pa, 0.0)
    return major, minor, pa, _report(rule, case, limit_major, limit_minor, swap)


def _report(
    rule: SizeRule,
    case: np.ndarray,
    limit_major: np.ndarray,
    limit_minor: np.ndarray,
    swap: np.ndarray,
) -> str:
    """How many loaded rows each size choice decided (no '; ' inside: the
    provenance notes are joined with it)."""
    n = int(case.size)
    circles = int(np.count_nonzero(case == _LIMIT_CIRCLE))
    ellipses = int(np.count_nonzero(case == _LIMITS_AS_ELLIPSE))
    gaussian = int(np.count_nonzero(case == _GAUSSIAN)) + circles + ellipses
    parts = [
        f"source sizes: {gaussian:,} of {n:,} rows Gaussian, {n - gaussian:,} points"
    ]
    if rule.sizes.has_upper_limits:
        both = int(np.count_nonzero(limit_major & limit_minor))
        only_major = int(np.count_nonzero(limit_major & ~limit_minor))
        only_minor = int(np.count_nonzero(~limit_major & limit_minor))
        parts.append(
            f"upper-limit axes loaded as {rule.upper_limits}: both axes on "
            f"{both:,} rows, the major only on {only_major:,}, the minor only "
            f"on {only_minor:,}"
        )
        if rule.upper_limits in ("half", "limit"):
            share = "half the" if rule.upper_limits == "half" else "the"
            parts.append(
                f"{circles:,} rows with both axes upper limits and no position "
                f"angle loaded as circles of {share} minor-axis limit"
            )
            oriented = ellipses + int(np.count_nonzero(case == _LIMITS_AS_POINT))
            parts.append(
                f"{oriented:,} rows with both axes upper limits and a position "
                f"angle loaded under limit_sizes_with_angle={rule.limits_with_angle}"
            )
    if rule.sizes.beam_convolved is not None:
        resolved = int(
            np.count_nonzero((case == _GAUSSIAN) | (case == _RESOLVED_NOT_ABOVE_BEAM))
        )
        not_above = int(np.count_nonzero(case == _RESOLVED_NOT_ABOVE_BEAM))
        parts.append(
            f"{resolved:,} judged resolved by {rule.resolved_test}, of which "
            f"{not_above:,} load as points (fitted major axis not above the beam)"
        )
    n_swap = int(np.count_nonzero(swap))
    if n_swap:
        parts.append(f"{n_swap:,} rows' axes swapped (minor above major)")
    return ", ".join(parts)
