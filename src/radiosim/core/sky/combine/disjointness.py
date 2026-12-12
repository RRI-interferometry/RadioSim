"""Physical disjointness rules for combined sky models.

These checks live in their own module because the rule set is the most
likely future-churn area: new diffuse/point catalogs may need new
provenance signals or alpha defaults.

Every input contributes a *diffuse layer* when it carries a HEALPix payload
and a *point layer* when it carries at least one point source, so a hybrid
contributes both. Every pair of layers from two different inputs is checked
(the layers inside one input are that input's own declaration). Footprints
decide first: a pair whose footprints are known to be disjoint shares no sky
and passes. Otherwise, by layer kinds:

========================  ====================================================
pair                      passes when
========================  ====================================================
diffuse + point           rule 2.1 (map fully source-subtracted), rule 2.2b
                          (per-channel subtraction the catalogue reaches) or
                          rule 2.2 (reference subtraction threshold equal to
                          the catalogue's completeness floor)
point + point             rule P: the two completeness bands, scaled with
                          ``alpha`` to one frequency, do not overlap
diffuse + diffuse         always, for double counting: provenance does not
                          name a map's emission components, so two components
                          cannot be told from two surveys of one emission; the
                          monopole and CMB rules still apply
========================  ====================================================
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..containers import (
    MonopoleConvention,
    SkyCoverage,
    SourceSubtractionStatus,
    SubtractionGateMode,
)
from ..containers.constants import SYNCHROTRON_SPECTRAL_INDEX, BrightnessConversion
from ..containers.model import SkyFormat
from ..support.healpix_geometry import scale_flux_power_law
from ..support.healpy import lazy_healpy as hp

if TYPE_CHECKING:
    from ..containers.model import SkyModel


MixedModelPolicy = Literal["error", "warn", "allow"]
FootprintRelation = Literal["disjoint", "overlapping", "unknown"]
LayerKind = Literal["diffuse", "point"]

#: Relative tolerance for "the scaled threshold equals the catalogue floor" in
#: rule 2.2: the power-law scaling is one multiplication and one ``**``, a few
#: units in the last place, far below this.
_TILE_RTOL = 1e-12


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


def model_layers(sky: SkyModel) -> tuple[LayerKind, ...]:
    """The layers an input contributes to the disjointness check.

    ``"diffuse"`` for a HEALPix payload, ``"point"`` for a non-empty point
    payload; a hybrid contributes both.
    """
    layers: list[LayerKind] = []
    if sky.healpix is not None:
        layers.append("diffuse")
    if sky.point is not None and not sky.point.is_empty:
        layers.append("point")
    return tuple(layers)


def _ring_parents(ring_inds: np.ndarray, nside: int, nside_out: int) -> np.ndarray:
    """NEST indices at ``nside_out`` of the parents of RING pixels at ``nside``."""
    nest = np.asarray(hp.ring2nest(nside, ring_inds), dtype=np.int64)
    factor = (nside // nside_out) ** 2
    return np.unique(nest // factor)


def footprint_relation(a: SkyModel, b: SkyModel) -> FootprintRelation:
    """Whether two inputs' declared footprints share sky.

    ``"overlapping"`` when either input is declared full-sky (it meets every
    other input), or when both carry a footprint in one coordinate frame and
    those share a pixel once the finer one is reduced to the coarser NSIDE
    (a parent pixel covers each child, so this never calls overlapping sky
    disjoint). ``"disjoint"`` when they share none. ``"unknown"`` otherwise:
    a footprint missing on either input, or footprints in different frames.
    Footprints are RING pixel lists.
    """
    pa, pb = a.provenance, b.provenance
    if SkyCoverage.FULL_SKY in (pa.sky_coverage, pb.sky_coverage):
        return "overlapping"
    fa, fb = pa.coverage_footprint, pb.coverage_footprint
    if fa is None or fb is None or fa.coordinate_frame != fb.coordinate_frame:
        return "unknown"
    nside = min(fa.nside, fb.nside)
    shared = np.intersect1d(
        _ring_parents(fa.hpx_inds, fa.nside, nside),
        _ring_parents(fb.hpx_inds, fb.nside, nside),
        assume_unique=True,
    )
    return "overlapping" if shared.size else "disjoint"


def _point_pair_failures(a: SkyModel, b: SkyModel, *, alpha: float) -> list[str]:
    """Rule P: why two catalogues sharing sky may hold the same sources.

    Passes (empty list) when both declare a completeness band at a frequency
    and the bands, ``b``'s scaled with ``alpha`` to ``a``'s frequency, do not
    overlap (one ends where or before the other starts). As in rule 2.2 the
    band is taken as the flux range the catalogue holds, and a source exactly
    on a shared edge is taken to be in one catalogue.
    """
    pa, pb = a.provenance, b.provenance
    if not (pa.has_flux_completeness and pb.has_flux_completeness):
        return [
            f"catalogs '{a.model_name}' and '{b.model_name}' share sky and at "
            "least one declares no flux_completeness_jy band at a "
            "flux_completeness_freq_hz, so nothing shows they hold different "
            "sources."
        ]
    assert pa.flux_completeness_jy is not None and pb.flux_completeness_jy is not None
    nu_a = pa.flux_completeness_freq_hz
    nu_b = pb.flux_completeness_freq_hz
    lo_a, hi_a = pa.flux_completeness_jy
    lo_b = scale_flux_power_law(pb.flux_completeness_jy[0], nu_b, nu_a, alpha=alpha)
    hi_b = scale_flux_power_law(pb.flux_completeness_jy[1], nu_b, nu_a, alpha=alpha)
    if hi_b <= lo_a or hi_a <= lo_b:
        return []
    assert nu_a is not None
    return [
        f"catalogs '{a.model_name}' ({lo_a:g} to {hi_a:g} Jy) and "
        f"'{b.model_name}' ({lo_b:g} to {hi_b:g} Jy scaled with "
        f"α={alpha:+.2f} to {nu_a / 1e6:.1f} MHz) share sky and their "
        f"completeness bands overlap in [{max(lo_a, lo_b):g}, "
        f"{min(hi_a, hi_b):g}] Jy: a source there can be in both."
    ]


def _disjoint_pair_failures(
    diffuse: SkyModel,
    point: SkyModel,
    *,
    alpha: float,
) -> list[str]:
    """Return a list of human-readable reasons why *diffuse* + *point* overlap.

    Empty list means the pair is disjoint (physically safe to combine): one
    of rules 2.1, 2.2b and 2.2 passed. A non-empty list reports the rule that
    applied to the diffuse layer's declared subtraction, with numerics.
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
            # ``flux_completeness_jy`` is a (lo, hi) band with lo <= hi. The map
            # lacks every source at or above the scaled threshold and keeps
            # every one below it, so the layers tile the flux axis only when
            # the catalogue starts exactly there: starting higher loses the
            # sources in between, starting lower counts them twice.
            completeness_min = float(completeness[0])
            if np.isclose(t_d_at_p, completeness_min, rtol=_TILE_RTOL, atol=0.0):
                return []
            if t_d_at_p < completeness_min:
                reasons.append(
                    f"diffuse '{diffuse.model_name}' is source-subtracted at "
                    f"{t_d:g} Jy@{nu_d / 1e6:.1f} MHz "
                    f"(scaled α={alpha:+.2f} to {t_d_at_p:.17g} Jy @ "
                    f"{nu_p / 1e6:.1f} MHz), but catalog '{point.model_name}' "
                    f"completeness starts at {completeness_min:.17g} Jy — "
                    f"sources in [{t_d_at_p:g}, {completeness_min:g}) Jy are "
                    "removed from the map and missing from the catalog "
                    "(coverage gap). Start the catalog at the scaled threshold."
                )
            else:
                reasons.append(
                    f"diffuse '{diffuse.model_name}' is source-subtracted at "
                    f"{t_d:g} Jy@{nu_d / 1e6:.1f} MHz "
                    f"(scaled α={alpha:+.2f} to {t_d_at_p:g} Jy @ "
                    f"{nu_p / 1e6:.1f} MHz), but catalog '{point.model_name}' "
                    f"completeness starts at {completeness_min:g} Jy — sources in "
                    f"[{completeness_min:g}, {t_d_at_p:g}) Jy are double-counted."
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

    return reasons


def _escalate(message: str, mixed_model_policy: MixedModelPolicy) -> None:
    """Raise under ``"error"``, warn under ``"warn"``, pass under ``"allow"``."""
    if mixed_model_policy == "error":
        raise ValueError(message)
    if mixed_model_policy == "warn":
        warnings.warn(message, UserWarning, stacklevel=4)


def _check_cmb_consistency(
    models: list[SkyModel], mixed_model_policy: MixedModelPolicy
) -> None:
    """The CMB rules: one CMB monopole per pixel, one CMB form per combination.

    - Two ``ABSOLUTE_WITH_CMB`` inputs whose footprints overlap or are not
      known to be disjoint would count the CMB monopole twice in the shared
      pixels: refused under every policy. Disjoint patches carry it once per
      pixel and pass, a union that covers the whole sky included.
    - Inputs that carry CMB (``ABSOLUTE_WITH_CMB``, or a declared
      ``cmb_brightness``) and declare different forms are refused under every
      policy: the combined map would hold the CMB in two brightness laws.
      When two or more carry CMB and one declares no form the check cannot be
      made, and the failure follows ``mixed_model_policy``. A single CMB
      carrier needs no form.
    """
    with_cmb = [
        m
        for m in models
        if m.provenance.monopole_convention == MonopoleConvention.ABSOLUTE_WITH_CMB
    ]
    for i, a in enumerate(with_cmb):
        for b in with_cmb[i + 1 :]:
            relation = footprint_relation(a, b)
            if relation == "disjoint":
                continue
            why = (
                "their footprints overlap"
                if relation == "overlapping"
                else "their footprints are not known to be disjoint (declare "
                "coverage_footprint on both)"
            )
            raise ValueError(
                "Cannot combine sky models that each include the CMB where "
                f"they share sky: {a.model_name!r} and {b.model_name!r} each "
                "declare monopole_convention='absolute_with_cmb' and "
                f"{why}, so the sum would count the CMB twice there. Keep the "
                "CMB in one input only: load the others without it "
                "(include_cmb=False), or remove it from them and declare "
                "monopole_convention='absolute_no_cmb'."
            )

    carriers = [
        m
        for m in models
        if m.provenance.monopole_convention == MonopoleConvention.ABSOLUTE_WITH_CMB
        or m.provenance.cmb_brightness is not None
    ]
    if len(carriers) < 2:
        return
    forms = {
        m.provenance.cmb_brightness
        for m in carriers
        if m.provenance.cmb_brightness is not None
    }
    if len(forms) > 1:
        listed = ", ".join(
            f"{m.model_name!r}: {m.provenance.cmb_brightness.value!r}"
            for m in carriers
            if m.provenance.cmb_brightness is not None
        )
        raise ValueError(
            "Cannot combine sky models that write the CMB in different "
            f"brightness forms ({listed}): the combined map would hold the CMB "
            "in two laws. Load them with one cmb_brightness."
        )
    undeclared = [m for m in carriers if m.provenance.cmb_brightness is None]
    if undeclared:
        names = ", ".join(repr(m.model_name) for m in undeclared)
        _escalate(
            f"Sky model(s) {names} carry the CMB but declare no cmb_brightness "
            "('rayleigh_jeans', 'thermodynamic' or 'linearized'), and "
            f"{len(carriers)} inputs carry it, so the combination cannot show "
            "they use one form. Declare provenance.cmb_brightness, or pass "
            "mixed_model_policy='warn' / 'allow' to override.",
            mixed_model_policy,
        )


def _check_monopole_consistency(
    models: list[SkyModel], mixed_model_policy: MixedModelPolicy = "error"
) -> None:
    """Raise / warn if ``monopole_convention`` is incompatible across inputs.

    Failure modes:

    - **Numerically wrong** — combining
      ``{ABSOLUTE_WITH_CMB | ABSOLUTE_NO_CMB}`` with ``MEAN_SUBTRACTED``
      always raises regardless of policy: the mean-subtracted map lacks a
      sky-average level the absolute one keeps. ``NO_MONOPOLE`` (a component
      with no sky-average level of its own) combines with every convention.
      The CMB rules of :func:`_check_cmb_consistency` run here too.
    - **Cannot verify** — an input with a HEALPix payload has
      ``MonopoleConvention.UNKNOWN``. Under ``mixed_model_policy="error"``
      (the default) this raises, since its sky-average level is undefined;
      ``"warn"`` emits a ``UserWarning`` and ``"allow"`` suppresses. An input
      with no HEALPix payload is exempt: a catalogue has no diffuse
      sky-average level, its sources add their own flux. A convention it does
      declare still takes part in the incompatibility check.
    """
    declared = [
        m.provenance.monopole_convention
        for m in models
        if m.provenance.monopole_convention
        not in (MonopoleConvention.UNKNOWN, MonopoleConvention.NO_MONOPOLE)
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
                    "(with_monopole) before combining. A component that has no "
                    "sky-average level of its own (CMB anisotropy) declares "
                    "'no_monopole' and combines with either."
                )

    _check_cmb_consistency(models, mixed_model_policy)

    unknown_models = [
        m
        for m in models
        if m.healpix is not None
        and m.provenance.monopole_convention == MonopoleConvention.UNKNOWN
    ]
    if not unknown_models:
        return
    names = ", ".join(repr(m.model_name) for m in unknown_models)
    _escalate(
        "Sky model(s) "
        f"{names} have monopole_convention=UNKNOWN. Each carries a HEALPix "
        "map, and combining a map whose sky-average level is undeclared "
        "produces an undefined sky-mean. Declare provenance.monopole_convention "
        "('absolute_with_cmb', 'absolute_no_cmb', 'mean_subtracted' or "
        "'no_monopole'; for a file that does not state it, pass the loader a "
        "provenance), or pass mixed_model_policy='warn' / 'allow' to override.",
        mixed_model_policy,
    )


def _pair_failures(
    a: SkyModel, b: SkyModel, *, alpha: float
) -> list[tuple[LayerKind, LayerKind, list[str]]]:
    """The failed layer pairs between two inputs, with their reasons."""
    relation = footprint_relation(a, b)
    if relation == "disjoint":
        return []
    where = (
        "footprints overlap"
        if relation == "overlapping"
        else "footprints not known to be disjoint"
    )
    failures: list[tuple[LayerKind, LayerKind, list[str]]] = []
    for kind_a in model_layers(a):
        for kind_b in model_layers(b):
            if kind_a == "diffuse" and kind_b == "point":
                reasons = _disjoint_pair_failures(a, b, alpha=alpha)
            elif kind_a == "point" and kind_b == "diffuse":
                reasons = _disjoint_pair_failures(b, a, alpha=alpha)
            elif kind_a == "point":
                reasons = _point_pair_failures(a, b, alpha=alpha)
            else:
                # diffuse + diffuse: no double-counting rule (module docstring).
                reasons = []
            if reasons:
                failures.append((kind_a, kind_b, [*reasons, f"({where})"]))
    return failures


def check_physical_disjointness(
    models: list[SkyModel],
    mixed_model_policy: MixedModelPolicy,
    *,
    alpha: float = SYNCHROTRON_SPECTRAL_INDEX,
    assume_disjoint: bool = False,
) -> None:
    """Validate that ``models`` can be physically summed without double-counting.

    Every pair of layers from two different inputs (a hybrid contributes a
    diffuse and a point layer) is checked; the table in the module docstring
    lists the rule for each pair of layer kinds. A pair whose declared
    footprints are disjoint shares no sky and passes before any rule. The
    rules:

    1. (rule 2.1, diffuse + point) The map is fully source-subtracted
       (``SourceSubtractionStatus.ALL``).
    2. (rule 2.2, diffuse + point) The map is source-subtracted at one
       reference frequency above a threshold that, scaled with ``alpha`` to
       the catalogue's completeness frequency, equals the catalogue's
       completeness floor (relative tolerance ``1e-12``): the layers then tile
       the flux axis. A threshold below the floor leaves a gap, one above it
       counts sources twice. (rule 2.2b) A map subtracted with
       ``gate_mode="per_channel"`` instead relies on the combine engine
       cutting the catalogue to the same channels, so the catalogue has to
       start at or below the lowest scaled threshold and reach the highest.
    3. (rule P, point + point) The two catalogues' completeness bands, scaled
       with ``alpha`` to one frequency, do not overlap.

    Diffuse + diffuse pairs pass the double-counting check (see the module
    docstring). Monopole-convention and CMB compatibility are checked first
    and separately; see :func:`_check_monopole_consistency`.

    The ``mixed_model_policy`` argument controls behavior on failure:

    - ``"error"`` — raise ``ValueError`` with the full diagnostic.  Unknown
      provenance or unknown footprints count as a failure (fail-closed).
    - ``"warn"``  — emit a ``UserWarning`` with the diagnostic and continue.
    - ``"allow"`` — suppress double-count checks and the escalation of
      undeclared monopole conventions and CMB forms (caller asserts
      responsibility).

    ``assume_disjoint=True`` is a narrower escape: it skips only the
    double-counting rules (after the monopole and CMB checks) and emits a
    ``UserWarning``. Monopole and CMB consistency are never bypassed.

    Parameters
    ----------
    models
        Models about to be combined.
    mixed_model_policy
        Enforcement level for double-count failures and undeclared monopole
        conventions or CMB forms.
    alpha
        Power-law spectral index used to scale source-subtraction thresholds
        and completeness bands between reference frequencies.  Default −0.7.
    assume_disjoint
        When True, skip double-counting rules after monopole checks.
    """
    # Monopole consistency: incompatible-known pairs always raise (those
    # are numerically wrong), and UNKNOWN escalates per ``mixed_model_policy``.
    _check_monopole_consistency(models, mixed_model_policy)

    if mixed_model_policy == "allow" or assume_disjoint:
        if assume_disjoint:
            warnings.warn(
                "assume_disjoint=True: skipping the double-counting checks. "
                "Monopole and CMB consistency were still enforced. Declare "
                "SkyProvenance fields (coverage_footprint, source_subtraction, "
                "source_subtraction_threshold_jy, source_subtraction_freq_hz, "
                "flux_completeness_jy, flux_completeness_freq_hz) when "
                "possible instead of relying on this override.",
                UserWarning,
                stacklevel=3,
            )
        return

    all_reasons: list[str] = []
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            for kind_a, kind_b, reasons in _pair_failures(a, b, alpha=alpha):
                all_reasons.append(
                    f"[{a.model_name} ({kind_a}) + {b.model_name} ({kind_b})]: "
                    + "; ".join(reasons)
                )

    if not all_reasons:
        return

    header = (
        "Sky models are not shown to be physically disjoint — combining them "
        "could lead to double-counting of sources. Each layer pair below "
        "shares sky and "
        "passed no rule that shows its layers hold different sources:"
    )
    hint = (
        "\nFix: declare the exact provenance fields on each model so the "
        "checker can verify disjointness:\n"
        "  • Any model — coverage_footprint=<SkyFootprint>: inputs whose "
        "footprints are disjoint share no sky and pass.\n"
        "  • Diffuse HEALPix — SkyProvenance(\n"
        "      source_subtraction=SourceSubtractionStatus.ABOVE_THRESHOLD "
        "or ALL,\n"
        "      source_subtraction_threshold_jy=<S*> Jy,\n"
        "      source_subtraction_freq_hz=<nu> Hz,\n"
        "      source_subtraction_gate_mode='reference' or 'per_channel',\n"
        "    )\n"
        "  • Point catalog — SkyProvenance(\n"
        "      flux_completeness_jy=(S_min, S_max) Jy,\n"
        "      flux_completeness_freq_hz=<nu> Hz,\n"
        "    )\n"
        "Alternatively: (a) use a source-subtracted diffuse template "
        "(radiosim.core.sky.operations.subtract_bright_sources or a "
        "pre-subtracted catalog like 'haslam'), or (b) set the catalog's "
        "flux_limit to the scaled diffuse threshold. If disjointness was "
        "verified out of band, pass assume_disjoint=True (keeps monopole "
        "checks) or set sky_model.mixed_model_policy='warn' / 'allow' "
        "(broader override)."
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
