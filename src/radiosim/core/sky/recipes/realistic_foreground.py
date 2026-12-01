"""High-level sky-model recipes that compose the RadioSim primitives into
physically-disjoint combinations suitable for visibility simulation.

The flagship recipe is :func:`realistic_foreground_sky`, which builds the
canonical three-layer low-frequency foreground (Jelić 2008 / SKA-Low 2025
style):

- a source-subtracted diffuse template (of the registered diffuse models only
  Haslam declares its source subtraction; any other template needs an explicit
  ``provenance`` override through ``diffuse_kwargs``);
- one bright point-source catalog above a chosen flux threshold;
- a Poisson realisation of the sub-threshold confusion background filling
  the gap between the catalog's completeness limit and the diffuse-map
  subtraction threshold.

Each layer is tagged with explicit :class:`SkyProvenance` so that the
disjointness check inside :func:`prepare_sky_model` confirms no
double-counting and the combined sky carries a coherent monopole.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ..combine.engine import MixedModelPolicy
from ..combine.pipeline import prepare_sky_model
from ..containers import SkyCoverage, SourceSubtractionStatus
from ..containers.constants import (
    DEFAULT_BRIGHT_CATALOG_FLUX_MIN_JY,
    DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
)
from ..containers.model import SkyFormat, SkyModel
from ..loaders.synthetic import load_poisson_confusion
from ..registry import loader_registry
from ..support.dnds import resolve_dn_ds
from ..support.healpix_geometry import scale_flux_power_law

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ..operations.region import SkyRegion

logger = logging.getLogger(__name__)


def _load_bright_catalog(
    name: str,
    flux_min_jy: float,
    *,
    region: SkyRegion | None,
    precision: PrecisionConfig,
    brightness_conversion: str,
    extra_kwargs: dict[str, Any] | None,
) -> SkyModel:
    """Invoke a registered catalog loader with a flux floor.

    Different loaders use different kwarg names for the flux-floor
    parameter — VizieR / RACS catalogs use ``flux_limit``, synthetic
    loaders use ``flux_min``.  This helper inspects the loader's signature
    and injects only the kwargs it accepts; user-supplied
    ``extra_kwargs`` always take precedence.

    Without a ``region`` the recipe asks for the whole sky, so a loader with
    a full-catalogue guard (the VizieR loaders' ``allow_full_catalog``) is
    passed ``allow_full_catalog=True``: the flux floor bounds that download.
    It is not passed when ``extra_kwargs`` names ``allow_full_catalog``,
    ``max_rows`` or ``region``, which then decide exactly as they would on a
    direct call to the loader.
    """
    resolved = loader_registry.resolve_callable(name)
    accepts: set[str]
    try:
        sig = inspect.signature(resolved.definition.loader)
        accepts = set(sig.parameters)
    except (TypeError, ValueError):
        accepts = set()

    kwargs: dict[str, Any] = {
        "brightness_conversion": brightness_conversion,
        "precision": precision,
    }
    if region is not None and "region" in accepts:
        kwargs["region"] = region

    extra_kwargs = dict(extra_kwargs or {})
    explicit_flux_floor_keys = {
        "flux_limit",
        "flux_min",
        "min_flux",
        "flux_floor",
        "flux_min_jy",
        "min_flux_jy",
        "bright_catalog_flux_min_jy",
    }
    has_explicit_flux_floor = any(
        key in extra_kwargs for key in explicit_flux_floor_keys
    )
    if "flux_limit" in accepts:
        kwargs["flux_limit"] = float(flux_min_jy)
    elif "flux_min" in accepts:
        kwargs["flux_min"] = float(flux_min_jy)
    elif not has_explicit_flux_floor:
        raise ValueError(
            f"Bright catalog loader '{name}' does not accept 'flux_limit' or "
            "'flux_min', so realistic_foreground cannot enforce "
            f"bright_catalog_flux_min_jy={flux_min_jy:g}. Provide an explicit "
            "equivalent flux floor in bright_catalog_kwargs or choose a loader "
            "with a supported flux-floor parameter."
        )

    whole_sky_opt_in = (
        region is None
        and "allow_full_catalog" in accepts
        and not extra_kwargs.keys() & {"allow_full_catalog", "max_rows", "region"}
    )
    if whole_sky_opt_in:
        kwargs["allow_full_catalog"] = True

    kwargs.update(extra_kwargs)
    if whole_sky_opt_in:
        floor = kwargs.get("flux_limit", kwargs.get("flux_min"))
        logger.info(
            "realistic_foreground_sky: loading every '%s' row at or above "
            "%s Jy over the whole sky (allow_full_catalog=True). Pass region=..., "
            "or max_rows or allow_full_catalog=False in bright_catalog_kwargs, "
            "to bound the download.",
            name,
            f"{floor:g}" if isinstance(floor, (int, float)) else repr(floor),
        )
    return resolved(**kwargs)


def _load_diffuse(
    name: str,
    *,
    nside: int,
    frequencies: np.ndarray,
    region: SkyRegion | None,
    include_cmb: bool,
    brightness_conversion: str,
    precision: PrecisionConfig,
    extra_kwargs: dict[str, Any] | None,
) -> SkyModel:
    loader = loader_registry.resolve_callable(name)
    kwargs: dict[str, Any] = {
        "nside": int(nside),
        "frequencies": np.asarray(frequencies, dtype=np.float64),
        "brightness_conversion": brightness_conversion,
        "precision": precision,
    }
    # Only the pygdsm loader has an ``include_cmb`` switch; PySM3 adds the CMB
    # as a component instead.
    if "include_cmb" in inspect.signature(loader.definition.loader).parameters:
        kwargs["include_cmb"] = include_cmb
    elif include_cmb:
        raise ValueError(
            f"Diffuse loader '{name}' has no include_cmb option. For 'pysm3', "
            "add the CMB as a component instead, e.g. "
            "diffuse_kwargs={'components': ['s1', 'c1']}, and leave "
            "include_cmb=False."
        )
    if region is not None:
        kwargs["region"] = region
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    return loader(**kwargs)


def _apply_recipe_coverage(
    sky: SkyModel,
    region: SkyRegion | None,
) -> SkyModel:
    """Normalize recipe components to explicit full/partial sky coverage."""
    if region is None:
        return sky

    coverage_footprint = sky.provenance.coverage_footprint
    if coverage_footprint is not None:
        coverage_footprint = coverage_footprint.intersect_mask(
            region.healpix_mask(
                coverage_footprint.nside,
                coordinate_frame=coverage_footprint.coordinate_frame,
            )
        )
    elif sky.provenance.is_full_sky:
        coverage_footprint = region.footprint()

    coverage_fraction = (
        coverage_footprint.coverage_fraction if coverage_footprint is not None else None
    )
    provenance = sky.provenance.replace(
        sky_coverage=SkyCoverage.PARTIAL_SKY,
        coverage_fraction=coverage_fraction,
        coverage_footprint=coverage_footprint,
        monopole_k=None,
    )
    return sky.replace(provenance=provenance)


def _require_scientific_diffuse_ready(
    diffuse_sky: SkyModel,
    *,
    diffuse_name: str,
    confusion_enabled: bool,
) -> None:
    """Reject diffuse inputs that are not already scientifically safe."""
    status = diffuse_sky.provenance.source_subtraction
    if confusion_enabled:
        if status is not SourceSubtractionStatus.ALL:
            raise ValueError(
                "confusion_flux_range_jy requires a strictly smooth diffuse "
                f"template with source_subtraction=ALL. Diffuse '{diffuse_name}' "
                f"declares {status.value!r}."
            )
        return

    if status not in (
        SourceSubtractionStatus.ALL,
        SourceSubtractionStatus.ABOVE_THRESHOLD,
    ):
        raise ValueError(
            "realistic_foreground_sky only accepts pre-subtracted diffuse "
            f"templates in scientific mode. Diffuse '{diffuse_name}' declares "
            f"source_subtraction={status.value!r}. Of the registered diffuse "
            "models only 'haslam' declares its source subtraction; for another "
            "template pass diffuse_kwargs={'provenance': SkyProvenance(...)} "
            "declaring how it was subtracted, or compose the layers manually "
            "outside this recipe."
        )


def _check_threshold_chain(
    *,
    bright_catalog_flux_min_jy: float,
    bright_catalog_freq_hz: float,
    confusion_flux_range_jy: tuple[float, float] | None,
    diffuse_sky: SkyModel,
) -> None:
    """Validate that bright catalog / confusion / diffuse subtraction tile the
    flux axis without overlap.

    Raises
    ------
    ValueError
        If any adjacent layers overlap in flux at the catalog's reference
        frequency.
    """
    # First, the confusion band itself must be sane.
    if confusion_flux_range_jy is not None:
        s_conf_min, s_conf_max = confusion_flux_range_jy
        if s_conf_min <= 0.0 or s_conf_max <= s_conf_min:
            raise ValueError(
                f"confusion_flux_range_jy must satisfy 0 < s_min < s_max; "
                f"got {confusion_flux_range_jy!r}."
            )
        if s_conf_max > bright_catalog_flux_min_jy + 1e-12:
            raise ValueError(
                f"Threshold-chain violation: confusion band reaches "
                f"{s_conf_max:g} Jy at {bright_catalog_freq_hz / 1e6:.1f} MHz "
                f"but the bright catalog only covers down to "
                f"{bright_catalog_flux_min_jy:g} Jy. Raise "
                "bright_catalog_flux_min_jy or lower confusion_flux_range_jy[1]."
            )

    if (
        confusion_flux_range_jy is not None
        and confusion_flux_range_jy[1] < bright_catalog_flux_min_jy - 1e-12
    ):
        raise ValueError(
            "Threshold-chain violation: confusion band only reaches "
            f"{confusion_flux_range_jy[1]:g} Jy at "
            f"{bright_catalog_freq_hz / 1e6:.1f} MHz, leaving a gap below the "
            f"bright catalog floor of {bright_catalog_flux_min_jy:g} Jy."
        )

    diffuse_subtraction_threshold_jy = (
        diffuse_sky.provenance.source_subtraction_threshold_jy
        if diffuse_sky.provenance.source_subtraction
        is SourceSubtractionStatus.ABOVE_THRESHOLD
        else None
    )
    diffuse_subtraction_freq_hz = (
        diffuse_sky.provenance.source_subtraction_freq_hz
        if diffuse_sky.provenance.source_subtraction
        is SourceSubtractionStatus.ABOVE_THRESHOLD
        else None
    )
    if diffuse_subtraction_threshold_jy is not None:
        thresh_at_cat = scale_flux_power_law(
            diffuse_subtraction_threshold_jy,
            diffuse_subtraction_freq_hz
            if diffuse_subtraction_freq_hz is not None
            else bright_catalog_freq_hz,
            bright_catalog_freq_hz,
        )
        if bright_catalog_flux_min_jy < thresh_at_cat - 1e-12:
            raise ValueError(
                "Threshold-chain violation: bright_catalog_flux_min_jy="
                f"{bright_catalog_flux_min_jy:g} Jy is below the diffuse "
                f"subtraction threshold scaled to the catalog's "
                f"{bright_catalog_freq_hz / 1e6:.1f} MHz reference "
                f"(~{thresh_at_cat:g} Jy).  Raise bright_catalog_flux_min_jy "
                "to at least the scaled threshold, or lower "
                "diffuse_subtraction_threshold_jy."
            )


@loader_registry.register_loader(
    "realistic_foreground",
    config_section="realistic_foreground",
    use_flag="use_realistic_foreground",
    representations=("healpix_map",),
    category="synthetic",
    # This recipe reaches the network through the loaders it dispatches to, not
    # through an import of its own: ``_load_diffuse`` resolves a diffuse model
    # (``pygdsm_data``) and ``_load_bright_catalog`` resolves a bright catalog
    # (``vizier``).  Both tokens are the ones those catalog entries declare in
    # ``registry/catalogs.py``.
    network_services=("pygdsm_data", "vizier"),
    config_fields=[
        "diffuse",
        "diffuse_kwargs",
        "bright_catalogs",
        "bright_catalog_kwargs",
        "bright_catalog_flux_min_jy",
        "confusion_flux_range_jy",
        "confusion_dn_ds",
        "confusion_spectral_index_dist",
        "nside",
        "include_cmb",
        "seed",
        "mixed_model_policy",
    ],
)
def realistic_foreground_sky(
    *,
    diffuse: str = "haslam",
    diffuse_kwargs: dict[str, Any] | None = None,
    bright_catalogs: str = "gleam",
    bright_catalog_kwargs: dict[str, Any] | None = None,
    bright_catalog_flux_min_jy: float = DEFAULT_BRIGHT_CATALOG_FLUX_MIN_JY,
    confusion_flux_range_jy: tuple[float, float] | None = None,
    confusion_dn_ds: str = "franzen2019_gleam_154mhz",
    confusion_spectral_index_dist: tuple[
        float, float
    ] = DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
    frequencies: np.ndarray,
    nside: int = 128,
    region: SkyRegion | None = None,
    include_cmb: bool = False,
    seed: int | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    precision: PrecisionConfig,
    mixed_model_policy: MixedModelPolicy = "error",
    memmap_path: str | None = None,
) -> SkyModel:
    """Build a three-layer physically-disjoint foreground sky.

    The returned model is the composite

        B_total = diffuse + bright_catalogs + poisson_confusion

    with each layer tagged so that the disjointness check in
    :func:`prepare_sky_model` confirms no double-counting.

    Parameters
    ----------
    diffuse
        Registered diffuse loader name. The template must declare
        ``source_subtraction`` ``ABOVE_THRESHOLD`` (or ``ALL`` when the
        confusion layer is enabled). Of the registered models only
        ``"haslam"`` does so out of the box; ``"gsm2016"``, ``"gsm2008"``,
        ``"lfsm"`` and ``"pysm3"`` are rejected unless ``diffuse_kwargs``
        carries an explicit ``provenance`` that declares their subtraction.
    diffuse_kwargs
        Extra keyword arguments forwarded to the diffuse loader.
    bright_catalogs
        One registered point-catalog loader name (despite the plural, exactly
        one catalog is loaded; several overlapping catalogs would need
        cross-match deduplication this recipe does not do). The catalog is
        loaded at ``flux_limit = bright_catalog_flux_min_jy``.
    bright_catalog_kwargs
        Extra keyword arguments forwarded to the bright-catalog loader; they
        override what the recipe passes. Without ``region`` the recipe passes
        ``allow_full_catalog=True`` to a loader that has that guard (the
        VizieR catalogs), so the whole sky is loaded down to the flux floor
        (1,745 GLEAM EGC rows at the default 3.3 Jy). An explicit
        ``allow_full_catalog``, ``max_rows`` or ``region`` here replaces that
        opt-in: ``{"allow_full_catalog": False}`` restores the loader's
        refusal, and ``{"max_rows": n}`` loads the first ``n`` rows the
        server returns (table order, not the brightest).
    bright_catalog_flux_min_jy
        Flux floor (Jy) for the bright catalog at its native reference
        frequency. Must be at least the diffuse subtraction threshold scaled
        to that frequency; the default (3.3 Jy) satisfies this for the default
        ``haslam`` + ``gleam`` pair. It also bounds the whole-sky download, so
        a lower floor fetches more rows.
    confusion_flux_range_jy
        Flux band (Jy) over which :func:`load_poisson_confusion` fills the
        sub-threshold population at the catalog's reference frequency.
        Defaults to ``None`` — no Poisson layer, the typical correct
        choice for observational diffuse maps (Haslam, GSM) that already
        contain the unresolved sub-threshold population as a smooth
        contribution.  Enable this layer ONLY when your diffuse template
        is *strictly smooth* (e.g. a synthetic Gaussian random field with
        ``source_subtraction=ALL`` declared); observational diffuse maps
        such as Haslam are rejected in this mode.
    confusion_dn_ds
        Validated dN/dS preset for the Poisson layer. The layer is drawn at the
        bright catalog's reference frequency, which must equal the preset's
        calibration frequency (``franzen2019_gleam_154mhz`` is 154 MHz; the
        other presets are 150 MHz), so e.g. the 200 MHz ``gleam`` catalog
        cannot be paired with any shipped preset.
    confusion_spectral_index_dist
        ``(mean, σ)`` for per-source spectral-index draw in the Poisson layer.
    frequencies
        Observation frequency grid (Hz).
    nside
        Output HEALPix nside.
    region
        Optional sky region restricting every loader. ``None`` (the default)
        builds the whole sky.
    include_cmb
        If True, the diffuse loader is asked to include the CMB directly.
        Only the pygdsm models accept it; for ``"pysm3"`` add a ``"c1"``
        component through ``diffuse_kwargs`` instead.
    seed
        RNG seed forwarded to the Poisson loader.
    brightness_conversion
        Temperature convention of the combined map. Defaults to
        ``"rayleigh-jeans"``, the convention every registered diffuse model's
        kelvins carry.
    mixed_model_policy
        Forwarded to :func:`prepare_sky_model`.  Defaults to ``"error"`` —
        this recipe is constructed to be disjoint and the checker should
        pass without any tolerance.

    Returns
    -------
    SkyModel
        Combined model in ``SkyFormat.HEALPIX`` representation.

    Raises
    ------
    ValueError
        If the threshold chain is physically inconsistent, if the bright
        catalog states no frequency for its fluxes, if the diffuse template is
        not already scientifically prepared, or if confusion is requested with
        a non-smooth diffuse layer.
    """
    freqs = np.asarray(frequencies, dtype=np.float64)
    if freqs.size == 0:
        raise ValueError("frequencies must be non-empty.")
    if not isinstance(bright_catalogs, str):
        names = (
            list(bright_catalogs)
            if isinstance(bright_catalogs, Sequence)
            else [bright_catalogs]
        )
        raise ValueError(
            "realistic_foreground_sky loads exactly one bright catalog; "
            f"bright_catalogs must be a single loader name, got {names!r}. "
            "Overlapping catalogs would double-count shared sources."
        )
    # Validate the preset before any (possibly network) loading.
    confusion_model = (
        resolve_dn_ds(confusion_dn_ds) if confusion_flux_range_jy is not None else None
    )

    # --- 1) Diffuse layer ---
    diffuse_sky = _load_diffuse(
        diffuse,
        nside=nside,
        frequencies=freqs,
        region=region,
        include_cmb=include_cmb,
        brightness_conversion=brightness_conversion,
        precision=precision,
        extra_kwargs=diffuse_kwargs,
    )
    diffuse_sky = _apply_recipe_coverage(diffuse_sky, region)
    _require_scientific_diffuse_ready(
        diffuse_sky,
        diffuse_name=diffuse,
        confusion_enabled=confusion_flux_range_jy is not None,
    )

    # --- 2) Bright catalogs ---
    catalog_skies: list[SkyModel] = []
    catalog_freqs: list[float] = []
    cat_sky = _load_bright_catalog(
        bright_catalogs,
        flux_min_jy=bright_catalog_flux_min_jy,
        region=region,
        precision=precision,
        brightness_conversion=brightness_conversion,
        extra_kwargs=bright_catalog_kwargs,
    )
    cat_sky = _apply_recipe_coverage(cat_sky, region)
    catalog_skies.append(cat_sky)
    nu = cat_sky.provenance.flux_completeness_freq_hz or cat_sky.reference_frequency
    if nu is None or nu <= 0:
        raise ValueError(
            f"Bright catalog loader '{bright_catalogs}' states no frequency for "
            "its fluxes, so its "
            f"{bright_catalog_flux_min_jy:g} Jy floor cannot be compared with the "
            "diffuse and confusion layers. For 'test_sources' pass "
            "bright_catalog_kwargs={'reference_frequency_hz': ...}."
        )
    catalog_freqs.append(float(nu))

    # --- 3) Threshold-chain check (per catalog frequency) ---
    _check_threshold_chain(
        bright_catalog_flux_min_jy=bright_catalog_flux_min_jy,
        bright_catalog_freq_hz=catalog_freqs[0],
        confusion_flux_range_jy=confusion_flux_range_jy,
        diffuse_sky=diffuse_sky,
    )

    # --- 4) Poisson confusion layer ---
    confusion_skies: list[SkyModel] = []
    if confusion_flux_range_jy is not None and confusion_model is not None:
        # The confusion band is defined at the catalog's reference frequency,
        # and load_poisson_confusion only evaluates a dN/dS at its own
        # calibration frequency, so the two must coincide.
        conf_freq = catalog_freqs[0]
        if not np.isclose(
            conf_freq, confusion_model.reference_frequency_hz, rtol=0.0, atol=1.0
        ):
            raise ValueError(
                "confusion_flux_range_jy is defined at the bright catalog's "
                f"{conf_freq / 1e6:.3f} MHz reference frequency, but "
                f"confusion_dn_ds={confusion_model.name!r} is calibrated at "
                f"{confusion_model.reference_frequency_hz / 1e6:.3f} MHz. Pick a "
                "dN/dS preset calibrated at the catalog frequency, or a catalog "
                "whose reference frequency matches the preset (e.g. 'tgss' at "
                "150 MHz with 'intema2017_tgss_150mhz')."
            )
        conf_sky = load_poisson_confusion(
            flux_range_jy=tuple(confusion_flux_range_jy),
            reference_frequency=conf_freq,
            dn_ds=confusion_dn_ds,
            region=region,
            representation="point_sources",
            seed=seed,
            spectral_index_dist=confusion_spectral_index_dist,
            brightness_conversion=brightness_conversion,
            precision=precision,
        )
        conf_sky = _apply_recipe_coverage(conf_sky, region)
        if conf_sky.n_point_sources > 0:
            confusion_skies.append(conf_sky)
        else:
            logger.info(
                "realistic_foreground_sky: Poisson confusion drew 0 sources — "
                "skipping empty layer."
            )

    # --- 5) Combine via prepare_sky_model (healpix_map representation) ---
    components = [diffuse_sky, *catalog_skies, *confusion_skies]
    combined = prepare_sky_model(
        components,
        representation=SkyFormat.HEALPIX,
        nside=nside,
        frequencies=freqs,
        mixed_model_policy=mixed_model_policy,
        brightness_conversion=brightness_conversion,
        precision=precision,
        memmap_path=memmap_path,
    )

    return combined


__all__ = ["realistic_foreground_sky"]
