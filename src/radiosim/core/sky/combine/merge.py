"""Provenance merge logic for combined sky models.

Extracted from ``combine.py`` so the provenance reduction rules can evolve
independently of the arithmetic and disjointness layers.  ``merge_provenance``
is decomposed into one small reducer per provenance field, each of which takes
the list of input models and returns the combined value(s) for its field.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..containers import (
    CmbBrightness,
    MonopoleConvention,
    SkyCoverage,
    SkyProvenance,
    SourceSubtractionStatus,
    SubtractionGateMode,
)
from ..containers.constants import (
    BrightnessConversion,
    brightness_temp_to_flux_density,
    flux_density_to_brightness_temp,
)

if TYPE_CHECKING:
    from ..containers.footprint import SkyFootprint
    from ..containers.model import SkyModel


def _merge_monopole_convention(models: list[SkyModel]) -> MonopoleConvention:
    """Reduce ``monopole_convention`` across inputs.

    UNKNOWN inputs are ignored; among declared conventions MEAN_SUBTRACTED
    wins, then ABSOLUTE_WITH_CMB, then ABSOLUTE_NO_CMB, and NO_MONOPOLE only
    when it is the only one (a component with no sky-average level adds none
    to the others').  An all-UNKNOWN set downgrades to UNKNOWN.
    (``_check_monopole_consistency`` has already rejected
    numerically-incompatible mixes upstream.)
    """
    conventions = {
        m.provenance.monopole_convention
        for m in models
        if m.provenance.monopole_convention != MonopoleConvention.UNKNOWN
    }
    if not conventions:
        return MonopoleConvention.UNKNOWN
    if conventions == {MonopoleConvention.NO_MONOPOLE}:
        return MonopoleConvention.NO_MONOPOLE
    if MonopoleConvention.MEAN_SUBTRACTED in conventions:
        return MonopoleConvention.MEAN_SUBTRACTED
    if MonopoleConvention.ABSOLUTE_WITH_CMB in conventions:
        return MonopoleConvention.ABSOLUTE_WITH_CMB
    return MonopoleConvention.ABSOLUTE_NO_CMB


def _merge_coverage(
    models: list[SkyModel],
) -> tuple[SkyCoverage, float | None, SkyFootprint | None]:
    """Reduce sky coverage to ``(coverage, fraction, footprint)``.

    Any FULL_SKY input ⇒ FULL_SKY (fraction 1.0).  Any UNKNOWN ⇒ UNKNOWN.
    Otherwise the partial footprints are unioned; a union that turns out
    full-sky is reported as FULL_SKY with no footprint.
    """
    coverages = [m.provenance.sky_coverage for m in models]
    if any(c == SkyCoverage.FULL_SKY for c in coverages):
        return SkyCoverage.FULL_SKY, 1.0, None
    if any(c == SkyCoverage.UNKNOWN for c in coverages):
        return SkyCoverage.UNKNOWN, None, None

    footprints = [m.provenance.coverage_footprint for m in models]
    if any(footprint is None for footprint in footprints):
        return SkyCoverage.UNKNOWN, None, None
    present = [footprint for footprint in footprints if footprint is not None]
    try:
        union = present[0].union(*present[1:])
    except (TypeError, ValueError):
        return SkyCoverage.UNKNOWN, None, None
    if union.is_full_sky:
        return SkyCoverage.FULL_SKY, 1.0, None
    return SkyCoverage.PARTIAL_SKY, union.coverage_fraction, union


def _merge_monopole_k(
    models: list[SkyModel],
    combined_coverage: SkyCoverage,
) -> tuple[float | None, str | None]:
    """Reduce ``monopole_k`` to ``(value, drop_reason)``.

    Naively summing monopoles is only correct when each layer contributes a
    *disjoint* DC level.  Two ABSOLUTE_WITH_CMB inputs both carry the CMB
    monopole (~2.725 K) and would double-count it; an UNKNOWN convention next
    to absolutes could already include the absolute level we're about to add.
    In either case the algebraic sum is dropped (``value=None``) with a reason
    so ``_combine_as_healpix_merge`` can fall back to the measured monopole of
    the assembled cube.
    """
    monopoles = [m.provenance.monopole_k for m in models]
    if combined_coverage != SkyCoverage.FULL_SKY or not all(
        m is not None for m in monopoles
    ):
        return None, None

    n_with_cmb = sum(
        1
        for m in models
        if m.provenance.monopole_convention == MonopoleConvention.ABSOLUTE_WITH_CMB
    )
    n_unknown = sum(
        1
        for m in models
        if m.provenance.monopole_convention == MonopoleConvention.UNKNOWN
    )
    n_absolute = sum(
        1
        for m in models
        if m.provenance.monopole_convention
        in (
            MonopoleConvention.ABSOLUTE_WITH_CMB,
            MonopoleConvention.ABSOLUTE_NO_CMB,
        )
    )
    if n_with_cmb > 1:
        return None, (
            "monopole_k dropped: multiple ABSOLUTE_WITH_CMB inputs would "
            "double-count the CMB"
        )
    if n_unknown and n_absolute:
        return None, (
            "monopole_k dropped: UNKNOWN monopole_convention alongside "
            "absolute inputs cannot be summed safely"
        )
    return float(sum(m for m in monopoles if m is not None)), None


def merge_monopole_in_intensity(
    models: list[SkyModel],
    *,
    frequency_hz: float,
    target: BrightnessConversion,
) -> float | None:
    """Merge declared monopoles as intensities, read back in ``target``.

    ``monopole_k`` is the sky-average brightness temperature of an input's
    first channel, in that input's own ``brightness_conversion`` label.
    Intensities add; Planck temperatures do not (Planck 50 mK + 30 mK is
    0.0766 K at 150 MHz, not 0.08 K). Each declared value is converted to
    specific intensity at ``frequency_hz`` (the first channel of the combined
    grid) in its own label, the intensities are summed, and the sum is
    converted once into ``target``. When every input and the target are
    Rayleigh-Jeans the kelvins are summed directly, which is the same sum
    without the round trip.

    For a uniform map the declared value is the map's temperature, and the
    merge equals the combined map. For a non-uniform Planck map the mean of
    the temperatures is not the temperature of the mean intensity, so the
    merge stands for the combined map only as far as each input's declared
    value does.

    Returns ``None`` (the combined cube's measured mean then stands in) when
    any input has no declared value, any declared value is non-finite (in any
    label), a value has no Planck intensity (``T < 0`` under ``planck``), or
    the summed intensity has no Planck temperature (``< 0``; exactly 0 reads
    back as 0 K). A Planck ``T = 0`` is zero intensity.
    """
    monopoles = [m.provenance.monopole_k for m in models]
    if any(value is None or not np.isfinite(value) for value in monopoles):
        return None
    labels = [BrightnessConversion(m.brightness_conversion) for m in models]
    rj = BrightnessConversion.RAYLEIGH_JEANS
    if target is rj and all(label is rj for label in labels):
        return float(sum(value for value in monopoles if value is not None))
    intensity = 0.0
    for value, label in zip(monopoles, labels, strict=True):
        assert value is not None
        if label is BrightnessConversion.PLANCK and value == 0.0:
            continue
        if label is BrightnessConversion.PLANCK and value < 0.0:
            return None
        # Specific intensity: flux density per steradian (solid angle 1 sr).
        intensity += float(
            brightness_temp_to_flux_density(
                np.asarray(value, dtype=np.float64), frequency_hz, 1.0, method=label
            )
        )
    if target is BrightnessConversion.PLANCK and intensity < 0.0:
        return None
    return float(
        flux_density_to_brightness_temp(
            np.asarray(intensity, dtype=np.float64),
            frequency_hz,
            1.0,
            method=target,
            zero_flux_is_empty=True,
        )
    )


def _merge_angular_resolution(
    models: list[SkyModel],
) -> tuple[float, float] | None:
    """Reduce ``angular_resolution_rad`` to the union of the input ranges.

    The combined model holds every scale any input holds, so the range runs
    from the smallest lower bound to the largest upper bound.  ``None`` if any
    input declares none.  Descriptive only: no disjointness rule reads it.
    """
    angular_ranges = [
        m.provenance.angular_resolution_rad
        for m in models
        if m.provenance.angular_resolution_rad is not None
    ]
    if len(angular_ranges) != len(models) or not angular_ranges:
        return None
    lo = min(r[0] for r in angular_ranges)
    hi = max(r[1] for r in angular_ranges)
    return (lo, hi)


def _merge_cmb_brightness(models: list[SkyModel]) -> CmbBrightness | None:
    """The one CMB form the inputs declare, or ``None`` when none declares one.

    ``_check_cmb_consistency`` has already refused inputs that declare two
    different forms.
    """
    forms = {
        m.provenance.cmb_brightness
        for m in models
        if m.provenance.cmb_brightness is not None
    }
    if len(forms) > 1:
        raise ValueError(
            f"Cannot merge sky models that declare different cmb_brightness: {forms}."
        )
    return next(iter(forms)) if forms else None


def _merge_source_subtraction(
    models: list[SkyModel],
) -> tuple[
    SourceSubtractionStatus,
    float | None,
    float | None,
    SubtractionGateMode | None,
    str | None,
]:
    """Reduce source-subtraction to ``(status, threshold, freq, gate, method)``.

    Promoted to ALL only when every input is ALL; ABOVE_THRESHOLD /
    INCOMPLETE / NONE only when homogeneous; else UNKNOWN.  ABOVE_THRESHOLD and
    INCOMPLETE additionally need one threshold and one gate mode shared by
    every contributor, because two different cuts are not one cut; otherwise
    the result is UNKNOWN.  Frequency and method carry through only when they
    are shared exactly.  Per-run subtraction reports are not merged.
    """
    statuses = {m.provenance.source_subtraction for m in models}
    if statuses == {SourceSubtractionStatus.ALL}:
        status = SourceSubtractionStatus.ALL
    elif statuses == {SourceSubtractionStatus.ABOVE_THRESHOLD}:
        status = SourceSubtractionStatus.ABOVE_THRESHOLD
    elif statuses == {SourceSubtractionStatus.NONE}:
        status = SourceSubtractionStatus.NONE
    elif statuses == {SourceSubtractionStatus.INCOMPLETE}:
        status = SourceSubtractionStatus.INCOMPLETE
    else:
        status = SourceSubtractionStatus.UNKNOWN

    thresholds = {m.provenance.source_subtraction_threshold_jy for m in models}
    gates = {m.provenance.source_subtraction_gate_mode for m in models}
    freqs = {m.provenance.source_subtraction_freq_hz for m in models}
    methods = {m.provenance.source_subtraction_method for m in models}
    threshold: float | None = None
    gate: SubtractionGateMode | None = None
    if status in (
        SourceSubtractionStatus.ABOVE_THRESHOLD,
        SourceSubtractionStatus.INCOMPLETE,
    ):
        if len(thresholds) == 1 and len(gates) == 1:
            threshold = next(iter(thresholds))
            gate = next(iter(gates))
        else:
            status = SourceSubtractionStatus.UNKNOWN
    freq = next(iter(freqs)) if threshold is not None and len(freqs) == 1 else None
    method = (
        next(iter(methods)) if threshold is not None and len(methods) == 1 else None
    )
    return status, threshold, freq, gate, method


def _merge_notes(
    models: list[SkyModel],
    extra_note: str | None,
) -> str | None:
    """Concatenate contributor notes, appending an optional ``extra_note``."""
    note_parts = [m.provenance.notes for m in models if m.provenance.notes]
    if extra_note is not None:
        note_parts.append(extra_note)
    return " + ".join(note_parts) if note_parts else None


def _merge_reader_conventions(
    models: list[SkyModel],
) -> tuple[tuple[str, str, str], ...]:
    """Every contributor's reader conventions, in order, each once."""
    merged: list[tuple[str, str, str]] = []
    for model in models:
        for triple in model.provenance.reader_conventions:
            if triple not in merged:
                merged.append(triple)
    return tuple(merged)


def merge_provenance(models: list[SkyModel]) -> SkyProvenance:
    """Merge provenance across combined input models.

    Each field is reduced by a dedicated helper (see the per-field reducers in
    this module).  ``flux_completeness_*`` is dropped to ``None`` after
    combination because composite support is no longer a single band.
    """
    combined_convention = _merge_monopole_convention(models)
    (
        combined_coverage,
        combined_coverage_fraction,
        combined_coverage_footprint,
    ) = _merge_coverage(models)
    combined_monopole_k, monopole_drop_reason = _merge_monopole_k(
        models, combined_coverage
    )
    combined_angular = _merge_angular_resolution(models)
    (
        combined_status,
        combined_threshold,
        combined_freq,
        combined_gate,
        combined_method,
    ) = _merge_source_subtraction(models)
    combined_notes = _merge_notes(models, monopole_drop_reason)

    return SkyProvenance(
        flux_completeness_jy=None,
        flux_completeness_freq_hz=None,
        angular_resolution_rad=combined_angular,
        sky_coverage=combined_coverage,
        coverage_fraction=combined_coverage_fraction,
        coverage_footprint=combined_coverage_footprint,
        monopole_convention=combined_convention,
        cmb_brightness=_merge_cmb_brightness(models),
        monopole_k=combined_monopole_k,
        source_subtraction=combined_status,
        source_subtraction_threshold_jy=combined_threshold,
        source_subtraction_freq_hz=combined_freq,
        source_subtraction_gate_mode=combined_gate,
        source_subtraction_method=combined_method,
        notes=combined_notes,
        reader_conventions=_merge_reader_conventions(models),
    )
