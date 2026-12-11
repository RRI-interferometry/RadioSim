"""Physical disjointness rules for combined sky models.

These checks live in their own module because the rule set is the most
likely future-churn area: new diffuse/point catalogs may need new
provenance signals, scale-separation thresholds, or alpha defaults.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

from ..containers import (
    MonopoleConvention,
    SourceSubtractionStatus,
    SubtractionGateMode,
)
from ..containers.constants import SYNCHROTRON_SPECTRAL_INDEX, BrightnessConversion
from ..containers.model import SkyFormat
from ..support.healpix_geometry import scale_flux_power_law

if TYPE_CHECKING:
    from ..containers.model import SkyModel


MixedModelPolicy = Literal["error", "warn", "allow"]


def classify_model(sky: SkyModel) -> frozenset[SkyFormat]:
    """Return the set of populated payloads on this model.

    Hybrid models return a frozenset containing both
    :data:`SkyFormat.POINT_SOURCES` and :data:`SkyFormat.HEALPIX`. Empty
    point payloads (zero sources) are not considered populated.
    """
    formats: set[SkyFormat] = set()
    if sky.point is not None and not sky.point.is_empty:
        formats.add(SkyFormat.POINT_SOURCES)
    if sky.healpix is not None:
        formats.add(SkyFormat.HEALPIX)
    return frozenset(formats)


def _disjoint_pair_failures(
    diffuse: SkyModel,
    point: SkyModel,
    *,
    alpha: float,
) -> list[str]:
    """Return a list of human-readable reasons why *diffuse* + *point* overlap.

    Empty list means the pair is disjoint (physically safe to combine).  A
    non-empty list is returned when *every* one of the three pass rules
    fails — each entry reports one failed rule with numerics.
    """
    reasons: list[str] = []
    d_prov = diffuse.provenance
    p_prov = point.provenance

    # Rule 2.1 — diffuse is fully source-subtracted.
    if d_prov.source_subtraction == SourceSubtractionStatus.ALL:
        return []

    # Rule 2.2b — diffuse is source-subtracted channel by channel. The combine
    # engine cuts the catalogue to the same channels (``threshold_cut``), so no
    # source is counted twice; a catalogue leaves a gap when its completeness
    # starts above the lowest scaled threshold (a source removed from the map in
    # some channel may be missing from the catalogue) or ends below the highest.
    if (
        d_prov.source_subtraction == SourceSubtractionStatus.ABOVE_THRESHOLD
        and d_prov.source_subtraction_gate_mode == SubtractionGateMode.PER_CHANNEL
    ):
        t_d = d_prov.source_subtraction_threshold_jy
        completeness = p_prov.flux_completeness_jy
        nu_p = p_prov.flux_completeness_freq_hz
        if (
            t_d is not None
            and diffuse.healpix is not None
            and completeness is not None
            and nu_p is not None
        ):
            scaled = [
                scale_flux_power_law(t_d, float(nu), nu_p, alpha=alpha)
                for nu in diffuse.healpix.frequencies
            ]
            lowest = min(scaled)
            highest = max(scaled)
            completeness_min = float(completeness[0])
            completeness_max = float(completeness[1])
            if completeness_min <= lowest and completeness_max >= highest:
                return []
            if completeness_min > lowest:
                reasons.append(
                    f"diffuse '{diffuse.model_name}' is source-subtracted per "
                    f"channel at {t_d:g} Jy (down to {lowest:g} Jy scaled with "
                    f"α={alpha:+.2f} to {nu_p / 1e6:.1f} MHz), but catalog "
                    f"'{point.model_name}' completeness starts at "
                    f"{completeness_min:g} Jy — sources in [{lowest:g}, "
                    f"{completeness_min:g}) Jy are removed from the map in some "
                    "channel and may be missing from the catalog (coverage gap)."
                )
            if completeness_max < highest:
                reasons.append(
                    f"diffuse '{diffuse.model_name}' is source-subtracted per "
                    f"channel at {t_d:g} Jy (up to {highest:g} Jy scaled with "
                    f"α={alpha:+.2f} to {nu_p / 1e6:.1f} MHz), but catalog "
                    f"'{point.model_name}' completeness ends at "
                    f"{completeness_max:g} Jy — sources in ({completeness_max:g}, "
                    f"{highest:g}] Jy are present in neither layer (coverage gap)."
                )
        else:
            reasons.append(
                f"diffuse '{diffuse.model_name}' declares a per_channel "
                "ABOVE_THRESHOLD subtraction but threshold / completeness metadata "
                "is incomplete (cannot verify)."
            )
    # Rule 2.2 — diffuse is source-subtracted at S* ≥ catalog completeness min.
    elif d_prov.source_subtraction == SourceSubtractionStatus.ABOVE_THRESHOLD:
        t_d = d_prov.source_subtraction_threshold_jy
        nu_d = d_prov.source_subtraction_freq_hz
        completeness = p_prov.flux_completeness_jy
        nu_p = p_prov.flux_completeness_freq_hz
        if (
            t_d is not None
            and completeness is not None
            and nu_d is not None
            and nu_p is not None
        ):
            t_d_at_p = scale_flux_power_law(t_d, nu_d, nu_p, alpha=alpha)
            # ``flux_completeness_jy`` is a (lo, hi) band; the layers tile the
            # flux axis disjointly only when the (frequency-scaled) diffuse
            # subtraction threshold sits at or below the *faint* edge of the
            # catalog's completeness band, not merely the first tuple element.
            completeness_min = float(completeness[0])
            completeness_max = float(completeness[1])
            if t_d_at_p <= completeness_min:
                if completeness_max >= t_d_at_p:
                    return []  # diffuse subtraction tiles below catalog coverage
                reasons.append(
                    f"diffuse '{diffuse.model_name}' is source-subtracted at "
                    f"{t_d:g} Jy@{nu_d / 1e6:.1f} MHz "
                    f"(scaled α={alpha:+.2f} to {t_d_at_p:g} Jy @ "
                    f"{nu_p / 1e6:.1f} MHz), but catalog '{point.model_name}' "
                    f"completeness ends at {completeness_max:g} Jy — sources in "
                    f"({completeness_max:g}, {t_d_at_p:g}] Jy are present in "
                    "neither layer (coverage gap)."
                )
            else:
                reasons.append(
                    f"diffuse '{diffuse.model_name}' is source-subtracted at "
                    f"{t_d:g} Jy@{nu_d / 1e6:.1f} MHz "
                    f"(scaled α={alpha:+.2f} to {t_d_at_p:g} Jy @ "
                    f"{nu_p / 1e6:.1f} MHz), but catalog '{point.model_name}' "
                    f"completeness starts at {completeness_min:g} Jy — sources in "
                    f"({completeness_min:g}, {t_d_at_p:g}] Jy are double-counted."
                )
        else:
            reasons.append(
                f"diffuse '{diffuse.model_name}' declares ABOVE_THRESHOLD but "
                "threshold / completeness metadata is incomplete (cannot verify)."
            )
    elif d_prov.source_subtraction == SourceSubtractionStatus.INCOMPLETE:
        report = d_prov.source_subtraction_report
        detail = "" if report is None else f": {report.summary()}"
        reasons.append(
            f"diffuse '{diffuse.model_name}' has source_subtraction=INCOMPLETE — "
            "at least one source above its threshold is not shown to have been "
            f"removed, so catalog '{point.model_name}' may count it twice{detail}."
        )
    elif d_prov.source_subtraction == SourceSubtractionStatus.NONE:
        reasons.append(
            f"diffuse '{diffuse.model_name}' has source_subtraction=NONE — it "
            f"still contains the bright extragalactic population that "
            f"catalog '{point.model_name}' also supplies."
        )
    else:
        reasons.append(
            f"diffuse '{diffuse.model_name}' has source_subtraction=UNKNOWN "
            "(declare provenance.source_subtraction to verify disjointness)."
        )

    # Rule 2.3 — angular-scale disjointness (scale separation).
    if (
        d_prov.angular_resolution_rad is not None
        and p_prov.angular_resolution_rad is not None
    ):
        d_theta_max = d_prov.angular_resolution_rad[1]
        p_theta_min = p_prov.angular_resolution_rad[0]
        if d_theta_max < p_theta_min:
            return []  # scale-separated by construction
        reasons.append(
            f"angular-scale ranges overlap: diffuse θ_max="
            f"{d_theta_max:.3g} rad ≥ point θ_min={p_theta_min:.3g} rad "
            "(not a valid scale-separation recipe)."
        )
    else:
        reasons.append(
            "angular-resolution metadata missing on at least one model "
            "(cannot verify scale separation)."
        )

    return reasons


def _check_monopole_consistency(
    models: list[SkyModel], mixed_model_policy: MixedModelPolicy = "error"
) -> None:
    """Raise / warn if ``monopole_convention`` is incompatible across inputs.

    Two failure modes:

    - **Numerically wrong** — combining
      ``{ABSOLUTE_WITH_CMB | ABSOLUTE_NO_CMB}`` with ``MEAN_SUBTRACTED``
      always raises regardless of policy. The result of summing those is
      undefined. So does combining two or more ``ABSOLUTE_WITH_CMB``
      inputs: each carries the CMB, and their sum would count it once per
      input.
    - **Cannot verify** — at least one model has
      ``MonopoleConvention.UNKNOWN``. Under ``mixed_model_policy="error"``
      (the default) this also raises, since silently combining models
      that did not declare their monopole convention produces an
      undefined sky-mean. ``"warn"`` emits a ``UserWarning`` and
      ``"allow"`` suppresses.
    """
    declared = [
        m.provenance.monopole_convention
        for m in models
        if m.provenance.monopole_convention != MonopoleConvention.UNKNOWN
    ]
    # Order-independent set of incompatible convention pairs. Using a
    # frozenset-of-frozensets (rather than ordered tuples keyed on
    # ``.value``) means an enum rename or reordering cannot silently break the
    # membership test.
    incompat_pairs = frozenset(
        {
            frozenset(
                {
                    MonopoleConvention.ABSOLUTE_WITH_CMB,
                    MonopoleConvention.MEAN_SUBTRACTED,
                }
            ),
            frozenset(
                {
                    MonopoleConvention.ABSOLUTE_NO_CMB,
                    MonopoleConvention.MEAN_SUBTRACTED,
                }
            ),
        }
    )
    for i, conv_i in enumerate(declared):
        for conv_j in declared[i + 1 :]:
            if frozenset({conv_i, conv_j}) in incompat_pairs:
                raise ValueError(
                    "Cannot combine sky models with incompatible monopole "
                    f"conventions: {conv_i.value!r} and {conv_j.value!r}. "
                    "Mean-subtract the absolute model (with_monopole_subtracted) "
                    "or add the monopole back to the mean-subtracted model "
                    "(with_monopole) before combining."
                )

    with_cmb = [
        m
        for m in models
        if m.provenance.monopole_convention == MonopoleConvention.ABSOLUTE_WITH_CMB
    ]
    if len(with_cmb) > 1:
        names = ", ".join(repr(m.model_name) for m in with_cmb)
        raise ValueError(
            "Cannot combine sky models that each include the CMB: "
            f"{names} each declare monopole_convention='absolute_with_cmb', and "
            "adding them would count the CMB once per model. Keep the CMB in "
            "one input only: load the others without it (include_cmb=False), "
            "or remove it from them and declare "
            "monopole_convention='absolute_no_cmb'."
        )

    unknown_models = [
        m
        for m in models
        if m.provenance.monopole_convention == MonopoleConvention.UNKNOWN
    ]
    if not unknown_models:
        return
    names = ", ".join(repr(m.model_name) for m in unknown_models)
    msg = (
        "Sky model(s) "
        f"{names} have monopole_convention=UNKNOWN. Combining without "
        "declaring the convention produces an undefined sky-mean — set "
        "provenance.monopole_convention before combining, or pass "
        "mixed_model_policy='warn' / 'allow' to override."
    )
    if mixed_model_policy == "error":
        raise ValueError(msg)
    if mixed_model_policy == "warn":
        warnings.warn(msg, UserWarning, stacklevel=3)


def check_physical_disjointness(
    models: list[SkyModel],
    mixed_model_policy: MixedModelPolicy,
    *,
    alpha: float = SYNCHROTRON_SPECTRAL_INDEX,
    assume_disjoint: bool = False,
) -> None:
    """Validate that ``models`` can be physically summed without double-counting.

    Implements the three pass rules from the realistic-foreground research:

    1. Diffuse is fully source-subtracted (``SourceSubtractionStatus.ALL``).
    2. Diffuse is source-subtracted above a threshold that, scaled to the
       point catalog's reference frequency, sits at or below the catalog's
       flux-completeness minimum (layers tile the flux axis disjointly). A
       diffuse map subtracted with ``gate_mode="per_channel"`` instead relies
       on the combine engine cutting the catalogue to the same channels, and
       only has to reach the catalogue's completeness maximum.
    3. Diffuse's maximum angular scale is strictly below the point model's
       minimum angular scale (scale-separation recipe).

    Monopole-convention compatibility is checked separately and raises
    under every policy when violated (numerically wrong, not merely suspect).

    The ``mixed_model_policy`` argument controls behavior on failure:

    - ``"error"`` — raise ``ValueError`` with the full diagnostic.  Unknown
      provenance on any cross-type pair counts as a failure (fail-closed).
    - ``"warn"``  — emit a ``UserWarning`` with the diagnostic and continue.
    - ``"allow"`` — suppress double-count checks and monopole UNKNOWN
      escalation (caller asserts responsibility).

    ``assume_disjoint=True`` is a narrower escape: it skips only the
    point-vs-diffuse double-counting rules (after monopole checks) and
    emits a ``UserWarning``. Monopole consistency is never bypassed.

    Parameters
    ----------
    models
        Models about to be combined.
    mixed_model_policy
        Enforcement level for double-count failures and UNKNOWN monopole
        conventions.
    alpha
        Power-law spectral index used to scale source-subtraction thresholds
        between the diffuse-map reference frequency and the catalog's
        completeness frequency.  Default −0.7.
    assume_disjoint
        When True, skip double-counting rules after monopole checks.
    """
    # Monopole consistency: incompatible-known pairs always raise (those
    # are numerically wrong), and UNKNOWN escalates per ``mixed_model_policy``.
    _check_monopole_consistency(models, mixed_model_policy)

    if mixed_model_policy == "allow" or assume_disjoint:
        if assume_disjoint:
            warnings.warn(
                "assume_disjoint=True: skipping point-vs-diffuse "
                "double-counting checks. Monopole consistency was still "
                "enforced. Declare SkyProvenance fields "
                "(source_subtraction, source_subtraction_threshold_jy, "
                "source_subtraction_freq_hz, flux_completeness_jy, "
                "flux_completeness_freq_hz, angular_resolution_rad) when "
                "possible instead of relying on this override.",
                UserWarning,
                stacklevel=3,
            )
        return

    # Pair each diffuse model against each point model and collect failures.
    diffuse_only = frozenset({SkyFormat.HEALPIX})
    diffuse_models = [m for m in models if classify_model(m) == diffuse_only]
    point_models = [m for m in models if SkyFormat.POINT_SOURCES in classify_model(m)]

    if not diffuse_models or not point_models:
        return  # same-type combinations: no point-vs-diffuse overlap possible

    all_reasons: list[str] = []
    for d in diffuse_models:
        for p in point_models:
            pair_reasons = _disjoint_pair_failures(d, p, alpha=alpha)
            if pair_reasons:
                all_reasons.append(
                    f"[{d.model_name} + {p.model_name}]: " + "; ".join(pair_reasons)
                )

    if not all_reasons:
        return

    header = (
        "Sky models are not physically disjoint — combining them would lead "
        "to double-counting of sources. Each diffuse+point pair below failed "
        "all three disjointness rules (source-subtracted ≥ catalog_min OR "
        "angular disjoint OR fully subtracted):"
    )
    hint = (
        "\nFix: declare the exact provenance fields on each model so the "
        "checker can verify disjointness:\n"
        "  • Diffuse HEALPix — SkyProvenance(\n"
        "      source_subtraction=SourceSubtractionStatus.ABOVE_THRESHOLD "
        "or ALL,\n"
        "      source_subtraction_threshold_jy=<S*> Jy,\n"
        "      source_subtraction_freq_hz=<nu> Hz,\n"
        "      source_subtraction_gate_mode='reference' or 'per_channel',\n"
        "      angular_resolution_rad=(theta_min, theta_max) rad,\n"
        "    )\n"
        "  • Point catalog — SkyProvenance(\n"
        "      flux_completeness_jy=(S_min, S_max) Jy,\n"
        "      flux_completeness_freq_hz=<nu> Hz,\n"
        "      angular_resolution_rad=(theta_min, theta_max) rad,\n"
        "    )\n"
        "Alternatively: (a) use a source-subtracted diffuse template "
        "(radiosim.core.sky.operations.subtract_bright_sources or a "
        "pre-subtracted catalog like 'haslam'), or (b) raise the catalog's "
        "flux_limit above the diffuse threshold. If disjointness was verified "
        "out of band, pass assume_disjoint=True (keeps monopole checks) or set "
        "sky_model.mixed_model_policy='warn' / 'allow' (broader override)."
    )
    message = header + "\n  - " + "\n  - ".join(all_reasons) + hint
    if mixed_model_policy == "error":
        raise ValueError(message)
    warnings.warn(message, UserWarning, stacklevel=3)


def resolve_brightness_conversion(
    models: list[SkyModel],
    requested: BrightnessConversion | str | None,
) -> BrightnessConversion:
    """Resolve output brightness conversion without silent clobbering."""
    values = {m.brightness_conversion for m in models}
    if requested is None:
        if not values:
            return BrightnessConversion.RAYLEIGH_JEANS
        if len(values) == 1:
            return next(iter(values))
        raise ValueError(
            "Cannot combine sky models with different brightness_conversion "
            f"settings without an explicit brightness_conversion target: {values}."
        )
    return BrightnessConversion(requested)


def resolve_combination_params(
    models: list[SkyModel],
    representation: SkyFormat | str | None,
) -> SkyFormat:
    """Return the requested representation, auto-detected when omitted."""
    # Coerce string to SkyFormat
    if isinstance(representation, str) and not isinstance(representation, SkyFormat):
        representation = SkyFormat(representation)

    # Auto-detect representation
    if representation is None:
        representation = (
            SkyFormat.HEALPIX
            if any(m.healpix is not None for m in models)
            else SkyFormat.POINT_SOURCES
        )

    return representation
