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
import math
import warnings
from collections.abc import Sequence
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from radiosim.utils.vizier_host import validate_vizier_host

from ..combine.disjointness import check_physical_disjointness
from ..combine.engine import MixedModelPolicy
from ..combine.pipeline import prepare_sky_model
from ..containers import (
    HealpixData,
    MonopoleConvention,
    SkyCoverage,
    SkyProvenance,
    SourceSubtractionStatus,
    SubtractionGateMode,
)
from ..containers.constants import (
    DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
    SYNCHROTRON_SPECTRAL_INDEX,
)
from ..containers.model import SkyFormat, SkyModel
from ..loaders.diffuse import declared_diffuse_provenance
from ..loaders.synthetic import load_poisson_confusion
from ..loaders.vizier.point_catalogs import gleam_catalog_key, release_catalog_key
from ..loaders.vizier.racs import racs_band
from ..operations.factories import create_empty
from ..operations.region import (
    CoordinateRangeRegion,
    SkyCircleRegion,
    SkyRectangleRegion,
    SkyRegion,
)
from ..registry import (
    RACS_CATALOGS,
    VIZIER_POINT_CATALOGS,
    ResolvedLoader,
    VizierCatalogEntry,
    loader_registry,
)
from ..support.dnds import DNDSModel, resolve_dn_ds
from ..support.healpix_geometry import scale_flux_power_law
from ..support.provenance_coverage import footprint_coverage

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

logger = logging.getLogger(__name__)

# The recipe's output is a HEALPix map, and a point source with a Gaussian shape
# cannot be binned into one. Flux (Jy) of the brightest row with a nonzero
# width of each VizieR table with Gaussian columns. Read from the CfA mirror on 2026-12-02, sorted by
# flux: NVSS 19 59 32.07 +40 43 47.9, 28.6 x 14.2 arcsec; SUMSS 13 25 15.17
# -43 03 07.6, 179.1 x 89.3 arcsec (one brighter row, 342 Jy, has zero width);
# TGSS 299.85254 +40.73056 deg, 109.3 x 31.6 arcsec; VLASS 187.70084534
# +12.39280387 deg, 14.2 x 3.5 arcsec, which every row selection keeps
# (DupFlag 0, MainSample 1, QualFlag 0). Each value is the flux the loader
# produces for that row (the served mJy times 0.001, read back through the
# loader on 2026-12-02; VLASS's 10054.172 mJy loads as 10.054172000000001 Jy).
# The loader keeps a row whose loaded flux is at or above the floor, and the
# server's cut is never stricter, so a floor at or below the value holds it.
_BRIGHTEST_EXTENDED_ROW_JY: dict[str, float] = {
    "nvss": 858.423,
    "sumss": 105.805,
    "tgss": 9228.06,
    "vlass": 10.054172000000001,
}


def _bright_catalog_request(
    name: str,
    flux_min_jy: float,
    *,
    region: SkyRegion | None,
    precision: PrecisionConfig,
    brightness_conversion: str,
    extra_kwargs: dict[str, Any] | None,
) -> tuple[ResolvedLoader, dict[str, Any], bool]:
    """The bright-catalog loader, the keywords it is called with, and whether
    the recipe added ``allow_full_catalog=True`` to them.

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
    if "vizier_host" in accepts:
        # A VizieR catalogue has no default host; asked for here, before any
        # request of the recipe.
        extra_kwargs["vizier_host"] = validate_vizier_host(
            extra_kwargs.get("vizier_host"),
            where="bright_catalog_kwargs['vizier_host']",
        )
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
    return resolved, kwargs, whole_sky_opt_in


def _load_bright_catalog(
    name: str,
    flux_min_jy: float,
    *,
    region: SkyRegion | None,
    precision: PrecisionConfig,
    brightness_conversion: str,
    extra_kwargs: dict[str, Any] | None,
) -> SkyModel:
    """Invoke a registered catalog loader with a flux floor
    (:func:`_bright_catalog_request`)."""
    resolved, kwargs, whole_sky_opt_in = _bright_catalog_request(
        name,
        flux_min_jy,
        region=region,
        precision=precision,
        brightness_conversion=brightness_conversion,
        extra_kwargs=extra_kwargs,
    )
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


def _loader_options(resolved: ResolvedLoader, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The value of every loader option: ``kwargs`` over the alias-bound
    defaults over the signature's defaults."""
    options: dict[str, Any] = {
        parameter.name: parameter.default
        for parameter in inspect.signature(
            resolved.definition.loader
        ).parameters.values()
        if parameter.default is not inspect.Parameter.empty
    }
    options.update(resolved.alias_defaults)
    options.update(kwargs)
    return options


def _vizier_catalog_key(resolved: ResolvedLoader, kwargs: dict[str, Any]) -> str | None:
    """Key of the VizieR table a loader call reads, or ``None`` for another
    loader.

    A GLEAM ``catalog`` or a MALS or LoTSS ``release`` the loader would refuse
    raises ``ValueError`` here, with the loader's own message, so the recipe
    refuses it before any request.
    """
    options = _loader_options(resolved, kwargs)
    name = resolved.canonical_name
    if name == "gleam":
        key = gleam_catalog_key(str(options["catalog"]))
    elif name == "mals":
        key = release_catalog_key("mals", str(options["release"]))
    elif name == "lotss":
        key = release_catalog_key("lotss", str(options["release"]))
    else:
        key = name
    return key if key in VIZIER_POINT_CATALOGS else None


def _declared_catalog_freqs_hz(
    resolved: ResolvedLoader, kwargs: dict[str, Any]
) -> tuple[float, ...]:
    """Every frequency (Hz) the loaded bright catalog's flux limit can be at,
    from registry metadata alone; empty when only the load can tell.

    One frequency for a catalog of one survey. For a catalog of several parts
    (WENSS), each part's: which one applies depends on the loaded rows.
    """
    if resolved.canonical_name == "racs":
        # An unknown band raises, with the loader's message.
        band = racs_band(str(_loader_options(resolved, kwargs)["band"]))
        return (float(RACS_CATALOGS[band].freq_mhz) * 1e6,)
    key = _vizier_catalog_key(resolved, kwargs)
    if key is None:
        return ()
    entry: VizierCatalogEntry = VIZIER_POINT_CATALOGS[key]
    if entry.survey_parts is not None:
        return tuple(
            sorted({float(p.freq_mhz) * 1e6 for p in entry.survey_parts.parts})
        )
    selection: str | None = _loader_options(resolved, kwargs).get("row_selection")
    return (float(entry.resolve_freq_mhz(selection)) * 1e6,)


def _declared_diffuse_provenance(
    name: str, extra_kwargs: dict[str, Any] | None
) -> SkyProvenance | None:
    """The source subtraction the diffuse loader will declare, without loading.

    The ``provenance`` in ``diffuse_kwargs`` if there is one, else the registry
    metadata of a pygdsm model. ``None`` when only the load can tell. Sky
    coverage and monopole are not the loaded map's.
    """
    resolved = loader_registry.resolve_callable(name)
    if resolved.canonical_name not in ("diffuse_sky", "pysm3"):
        return None
    options = _loader_options(resolved, dict(extra_kwargs or {}))
    given = options.get("provenance")
    if given is not None:
        return given if isinstance(given, SkyProvenance) else None
    if resolved.canonical_name != "diffuse_sky":
        return None
    return declared_diffuse_provenance(str(options["model"]))


def _is_finite_number(value: object) -> bool:
    """Whether ``value`` is a real number (not a ``bool``) that is finite."""
    if isinstance(value, bool):
        return False
    return isinstance(value, Real) and math.isfinite(float(value))


def _sent_catalog_floor(
    flux_min_jy: float, kwargs: dict[str, Any]
) -> tuple[str, float] | None:
    """The floor ``bright_catalog_kwargs`` sends the loader in place of
    ``bright_catalog_flux_min_jy`` (its ``flux_limit`` or ``flux_min``), by
    name, or ``None`` when it sends none or the same value.

    A sent floor that is not a finite number raises here, before any load, as
    the VizieR and RACS loaders would after the diffuse load.
    """
    for key in ("flux_limit", "flux_min"):
        if key not in kwargs:
            continue
        sent: object = kwargs[key]
        if not _is_finite_number(sent):
            raise ValueError(
                f"bright_catalog_kwargs[{key!r}] must be a finite number of Jy, "
                f"got {sent!r}."
            )
        if float(cast(float, sent)) != float(flux_min_jy):
            return f"bright_catalog_kwargs[{key!r}]", float(cast(float, sent))
        return None
    return None


def _reject_invalid_row_limit(resolved: ResolvedLoader, kwargs: dict[str, Any]) -> None:
    """Refuse, before any request, a VizieR ``max_rows`` the loader would
    refuse (0, a negative number or ``True``).

    The loader refuses it too, but the recipe loads a catalog that needs the
    network only after the diffuse map, which may be downloaded first.
    """
    if _vizier_catalog_key(resolved, kwargs) is None:
        return
    from ..loaders.vizier.core import check_row_limit

    check_row_limit(_loader_options(resolved, kwargs).get("max_rows"))


def _reject_whole_sky_gaussian_catalog(
    name: str, resolved: ResolvedLoader, kwargs: dict[str, Any]
) -> None:
    """Refuse, before the download, a whole-sky load that is sure to hold an
    extended source.

    A ``region`` or ``max_rows`` load is let through: it can hold no row with
    a width (SUMSS and VLASS list bright rows with zero width) or no row at
    all, and is refused after the load if it holds a row with a width. (A
    ``max_rows`` load the answer reaches can still fail the disjointness
    check of the combination; see ``bright_catalog_kwargs`` of
    :func:`realistic_foreground_sky`.)
    """
    key = _vizier_catalog_key(resolved, kwargs)
    brightest = None if key is None else _BRIGHTEST_EXTENDED_ROW_JY.get(key)
    if brightest is None:
        return
    options = _loader_options(resolved, kwargs)
    if options.get("region") is not None or options.get("max_rows"):
        return
    floor = float(options["flux_limit"])
    if floor > brightest:
        return
    raise ValueError(
        f"realistic_foreground_sky cannot use '{name}' over the whole sky down to "
        f"{floor!r} Jy: its rows carry Gaussian shapes, at least one row of nonzero "
        f"width loads at or above that ({brightest!r} Jy), and the recipe's HEALPix "
        "output cannot rasterize extended Gaussian sources. Nothing was "
        "downloaded. Choose a catalog without shapes, or combine the point "
        "catalog and the diffuse map yourself in hybrid mode "
        "(visibility.sky_representation: hybrid)."
    )


def _diffuse_stand_in(
    diffuse_name: str,
    diffuse_provenance: SkyProvenance,
    frequencies: np.ndarray,
    precision: PrecisionConfig,
) -> SkyModel:
    """An NSIDE 1 map that carries the diffuse layer's provenance, for the
    combination's own checks before the map is loaded."""
    return SkyModel(
        healpix=HealpixData(
            maps=np.ones((frequencies.size, 12)),
            nside=1,
            frequencies=frequencies,
            coordinate_frame="icrs",
        ),
        model_name=diffuse_name,
        provenance=diffuse_provenance,
        precision=precision,
    )


def _check_layer_monopoles(
    diffuse_provenance: SkyProvenance,
    catalog_monopole: MonopoleConvention | None,
    *,
    diffuse_name: str,
    catalog_name: str,
    mixed_model_policy: MixedModelPolicy,
    frequencies: np.ndarray,
    precision: PrecisionConfig,
) -> None:
    """Run the combination's monopole rule on the layers' declared conventions.

    ``check_physical_disjointness`` (inside :func:`prepare_sky_model`) checks
    the monopole conventions of every layer, an empty one included, before
    anything else: a mean-subtracted layer beside an absolute one raises under
    every policy, and a layer of ``UNKNOWN`` convention raises under
    ``mixed_model_policy="error"``. Both depend only on the declared
    conventions, so they are run here on stand-ins. ``catalog_monopole`` is
    ``None`` when only the catalogue's load can tell; the diffuse layer is
    then checked alone.
    """
    diffuse = _diffuse_stand_in(
        diffuse_name, diffuse_provenance, frequencies, precision
    )
    if catalog_monopole is not None:
        catalog = create_empty(
            catalog_name,
            precision=precision,
            provenance=SkyProvenance(monopole_convention=catalog_monopole),
        )
        # "allow" stops after the monopole rule; an incompatible pair still
        # raises there.
        check_physical_disjointness([diffuse, catalog], "allow")
    if mixed_model_policy == "error":
        check_physical_disjointness([diffuse], "error")


def _check_local_catalog_disjoint(
    cat_sky: SkyModel,
    *,
    catalog_name: str,
    bright_catalog_flux_min_jy: float,
    diffuse_name: str,
    diffuse_provenance: SkyProvenance,
    frequencies: np.ndarray,
    precision: PrecisionConfig,
) -> None:
    """Run the combination's own disjointness check before the diffuse map is
    loaded, on an NSIDE 1 stand-in that carries the declared subtraction."""
    stand_in = _diffuse_stand_in(
        diffuse_name, diffuse_provenance, frequencies, precision
    )
    try:
        check_physical_disjointness([stand_in, cat_sky], "error")
    except ValueError as exc:
        band = cat_sky.provenance.flux_completeness_jy
        unmet = (
            f" (it declares the flux band {band[0]:g} to {band[1]:g} Jy, so its "
            f"loader did not apply the recipe's {bright_catalog_flux_min_jy:g} Jy "
            "floor)"
            if band is not None and band[0] < bright_catalog_flux_min_jy
            else ""
        )
        raise ValueError(
            f"Bright catalog '{catalog_name}'{unmet} cannot be combined with "
            f"diffuse '{diffuse_name}'. {exc}"
        ) from exc


def _require_diffuse_output_frame(
    name: str, extra_kwargs: dict[str, Any] | None
) -> None:
    """Refuse, before any load, a registered diffuse loader given no frame."""
    resolved = loader_registry.resolve_callable(name)
    if resolved.canonical_name not in ("diffuse_sky", "pysm3"):
        return
    if "output_frame" in (extra_kwargs or {}):
        return
    raise ValueError(
        f"realistic_foreground_sky: diffuse '{name}' needs an output frame. Pass "
        "diffuse_kwargs={'output_frame': 'icrs'} to rotate the Galactic map into "
        "ICRS at the model's native resolution, or {'output_frame': 'galactic'} "
        "to keep its Galactic pixels with no interpolation. Nothing was loaded."
    )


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
            f"Diffuse loader '{name}' has no include_cmb option. PySM3 has no "
            "CMB monopole: its CMB presets (c1-c4) are anisotropy maps with "
            "zero mean, so a pysm3 template carries no 2.725 K whatever its "
            "components. Use a pygdsm template with include_cmb for the "
            "monopole, and leave include_cmb=False here."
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
    """Coverage of a layer its loader was asked to load inside ``region``.

    ``region`` is the region the loader was called with (``None``: the whole
    sky, and the layer keeps its own coverage). The layer's footprint (its
    survey footprint, or the whole sky) is cut to the region: ``PARTIAL_SKY``,
    or ``FULL_SKY`` when the region holds every pixel of the footprint's grid.
    """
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

    coverage = footprint_coverage(coverage_footprint)
    provenance = sky.provenance.replace(
        sky_coverage=coverage.sky_coverage,
        coverage_fraction=coverage.coverage_fraction,
        coverage_footprint=coverage.coverage_footprint,
        monopole_k=None,
    )
    return sky.replace(provenance=provenance)


def _degrees(angle: object) -> float:
    """``angle.deg`` as a float; astropy's angle attributes are untyped."""
    return float(cast(Any, angle).deg)


def _region_parameters(region: SkyRegion) -> tuple[float, ...] | None:
    """The numbers a sky circle, coordinate range or sky rectangle is built
    from, in degrees, else ``None``."""
    if isinstance(region, SkyCircleRegion):
        centre = cast(Any, region.center)
        return (_degrees(centre.ra), _degrees(centre.dec), _degrees(region.radius))
    if isinstance(region, CoordinateRangeRegion):
        return (
            region.ra_min_deg,
            region.ra_max_deg,
            region.dec_min_deg,
            region.dec_max_deg,
        )
    if isinstance(region, SkyRectangleRegion):
        centre = cast(Any, region.center)
        return (
            _degrees(centre.ra),
            _degrees(centre.dec),
            _degrees(region.width),
            _degrees(region.height),
        )
    return None


def _same_region(a: object, b: SkyRegion) -> bool:
    """Whether ``a`` is the region ``b``: the same object, or a sky circle,
    coordinate range or sky rectangle of the same kind built from the same
    numbers (after the region's own normalization: a centre's right ascension
    wrapped into [0, 360)).

    Any other region, a union among them, is the same only as the same object.
    ``SkyRegion`` defines no equality of its own, so ``==`` tests identity.
    """
    if a is b:
        return True
    if not isinstance(a, SkyRegion) or type(a) is not type(b):
        return False
    params = _region_parameters(a)
    return params is not None and params == _region_parameters(b)


def _apply_combined_region_coverage(
    combined: SkyModel,
    diffuse_sky: SkyModel,
    region: SkyRegion,
) -> SkyModel:
    """Coverage of a recipe sky whose layers were all loaded inside ``region``.

    The merge rule unions the layers' footprints and reports UNKNOWN when one
    is unknown, as it is for a catalog whose survey footprint RadioSim does not
    package (``3c``). Here the union is known anyway: every layer lies inside
    the region, and the diffuse layer fills it.
    """
    footprint = diffuse_sky.provenance.coverage_footprint
    if (
        combined.provenance.sky_coverage is not SkyCoverage.UNKNOWN
        or footprint is None
        or footprint.is_full_sky
        or footprint
        != region.footprint(
            nside=footprint.nside, coordinate_frame=footprint.coordinate_frame
        )
    ):
        return combined
    return combined.replace(
        provenance=combined.provenance.replace(
            sky_coverage=SkyCoverage.PARTIAL_SKY,
            coverage_fraction=footprint.coverage_fraction,
            coverage_footprint=footprint,
            monopole_k=None,
        )
    )


def _require_scientific_diffuse_ready(
    diffuse_provenance: SkyProvenance,
    *,
    diffuse_name: str,
    confusion_enabled: bool,
) -> None:
    """Reject diffuse inputs that are not already scientifically safe."""
    status = diffuse_provenance.source_subtraction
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


def _at_catalog_freq(bright_catalog_freqs_hz: tuple[float, ...]) -> str:
    """Where a threshold-chain message says the catalog's fluxes are."""
    if len(bright_catalog_freqs_hz) == 1:
        return f" at {bright_catalog_freqs_hz[0] / 1e6:.1f} MHz"
    if bright_catalog_freqs_hz:
        listed = " or ".join(f"{f / 1e6:.1f}" for f in bright_catalog_freqs_hz)
        return f" at the catalog's reference frequency ({listed} MHz)"
    return (
        " at the catalog's reference frequency (not known before the catalog is loaded)"
    )


def _confusion_band_violation(
    floor_jy: float,
    *,
    floor_name: str,
    confusion_flux_range_jy: tuple[float, float],
    bright_catalog_freqs_hz: tuple[float, ...],
) -> str | None:
    """The message for a confusion band whose top does not meet the bright
    catalog's floor ``floor_jy`` (a double count above it, a gap below it), or
    ``None`` when the two meet. The band must already be sane."""
    at_freq = _at_catalog_freq(bright_catalog_freqs_hz)
    s_conf_max = confusion_flux_range_jy[1]
    if s_conf_max > floor_jy + 1e-12:
        return (
            f"Threshold-chain violation: confusion band reaches "
            f"{s_conf_max:g} Jy{at_freq} but the bright catalog only covers "
            f"down to {floor_jy:g} Jy, so a source between {floor_jy:g} and "
            f"{s_conf_max:g} Jy would be in both layers. Raise {floor_name} or "
            "lower confusion_flux_range_jy[1]."
        )
    if s_conf_max < floor_jy - 1e-12:
        return (
            "Threshold-chain violation: confusion band only reaches "
            f"{s_conf_max:g} Jy{at_freq}, leaving a gap below the bright catalog "
            f"floor {floor_name}={floor_jy:g} Jy: a source between "
            f"{s_conf_max:g} and {floor_jy:g} Jy would be in neither layer."
        )
    return None


def _check_sent_floor_confusion_band(
    sent_floor: tuple[str, float],
    *,
    confusion_flux_range_jy: tuple[float, float],
    bright_catalog_freqs_hz: tuple[float, ...],
    mixed_model_policy: MixedModelPolicy,
) -> None:
    """Hold the confusion band against the floor ``bright_catalog_kwargs``
    sends the loader in place of ``bright_catalog_flux_min_jy``.

    The combination never compares one point layer with another, so a gap or
    a double count between the bright catalog and the confusion layer is the
    recipe's own rule. At the recipe's floor it raises under every policy
    (:func:`_check_threshold_chain`); at a sent floor it follows
    ``mixed_model_policy``: raises under ``"error"``, warns under ``"warn"``
    and passes silently under ``"allow"``. It needs no data, so it runs before
    any load.
    """
    floor_name, floor_jy = sent_floor
    violation = _confusion_band_violation(
        floor_jy,
        floor_name=floor_name,
        confusion_flux_range_jy=confusion_flux_range_jy,
        bright_catalog_freqs_hz=bright_catalog_freqs_hz,
    )
    if violation is None or mixed_model_policy == "allow":
        return
    if mixed_model_policy == "error":
        raise ValueError(violation)
    warnings.warn(violation, UserWarning, stacklevel=3)


def _check_threshold_chain(
    *,
    bright_catalog_flux_min_jy: float,
    floor_name: str = "bright_catalog_flux_min_jy",
    bright_catalog_freqs_hz: tuple[float, ...],
    confusion_flux_range_jy: tuple[float, float] | None,
    diffuse_provenance: SkyProvenance | None,
    diffuse_frequencies_hz: tuple[float, ...],
) -> None:
    """Validate that bright catalog / confusion / diffuse subtraction tile the
    flux axis without overlap.

    ``floor_name`` names the floor in the messages: the recipe's
    ``bright_catalog_flux_min_jy``, or the floor ``bright_catalog_kwargs``
    sends the loader instead.

    ``bright_catalog_freqs_hz`` holds every frequency the catalog's flux limit
    can be at. After the load it is the one frequency; before it, what the
    registry knows (:func:`_declared_catalog_freqs_hz`). A check that needs the
    frequency raises only if it fails at every one of them, so it is skipped
    when there is none. ``diffuse_provenance`` is ``None`` while the diffuse
    subtraction is unknown.

    A diffuse map subtracted with ``gate_mode="reference"`` lacks a source in
    every channel once it reaches the threshold at the threshold frequency, so
    the catalog must not reach below that threshold scaled to its own frequency
    (those sources would be counted twice). A map subtracted with
    ``gate_mode="per_channel"`` lacks a source in each channel
    (``diffuse_frequencies_hz``) where the source reaches the threshold there;
    the combine cuts the catalog to the same channels, so a fainter catalog
    floor counts nothing twice, but the catalog must reach down to the lowest
    of the per-channel thresholds scaled to its frequency, or a source removed
    from the map in some channel may be in neither layer.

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
        violation = _confusion_band_violation(
            bright_catalog_flux_min_jy,
            floor_name=floor_name,
            confusion_flux_range_jy=confusion_flux_range_jy,
            bright_catalog_freqs_hz=bright_catalog_freqs_hz,
        )
        if violation is not None:
            raise ValueError(violation)

    if (
        diffuse_provenance is None
        or diffuse_provenance.source_subtraction
        is not SourceSubtractionStatus.ABOVE_THRESHOLD
        or diffuse_provenance.source_subtraction_threshold_jy is None
        or not bright_catalog_freqs_hz
    ):
        return
    threshold_jy = diffuse_provenance.source_subtraction_threshold_jy
    if (
        diffuse_provenance.source_subtraction_gate_mode
        is SubtractionGateMode.PER_CHANNEL
    ):
        lowest, freq_hz = max(
            (
                min(
                    scale_flux_power_law(threshold_jy, channel_hz, cat_hz)
                    for channel_hz in diffuse_frequencies_hz
                ),
                cat_hz,
            )
            for cat_hz in bright_catalog_freqs_hz
        )
        if bright_catalog_flux_min_jy > lowest + 1e-12:
            raise ValueError(
                f"Threshold-chain violation: {floor_name}="
                f"{bright_catalog_flux_min_jy:g} Jy is above the diffuse map's "
                f"per-channel subtraction threshold of {threshold_jy:g} Jy, which "
                "scaled from its channels to the catalog's "
                f"{freq_hz / 1e6:.1f} MHz reference reaches down to "
                f"~{lowest:g} Jy: a source removed from the map in some channel "
                f"may be in neither layer. Lower {floor_name} to at "
                "most the lowest scaled threshold (the combine cuts the catalog "
                "to the map's channels, so a fainter floor counts nothing twice)."
            )
        return
    threshold_freq_hz = diffuse_provenance.source_subtraction_freq_hz
    scaled = [
        (
            scale_flux_power_law(
                threshold_jy,
                threshold_freq_hz if threshold_freq_hz is not None else freq_hz,
                freq_hz,
            ),
            freq_hz,
        )
        for freq_hz in bright_catalog_freqs_hz
    ]
    # The map lacks every source at or above the scaled threshold and keeps
    # every one below it, so the floor must sit exactly there (to the
    # combination's relative 1e-12): lower counts sources twice, higher loses
    # them. Raise only when no candidate frequency fits.
    if any(
        np.isclose(bright_catalog_flux_min_jy, thresh, rtol=1e-12, atol=0.0)
        for thresh, _ in scaled
    ):
        return
    thresh_at_cat, freq_hz = min(scaled)
    if bright_catalog_flux_min_jy < thresh_at_cat:
        raise ValueError(
            f"Threshold-chain violation: {floor_name}="
            f"{bright_catalog_flux_min_jy:g} Jy is below the diffuse "
            f"subtraction threshold scaled to the catalog's "
            f"{freq_hz / 1e6:.1f} MHz reference "
            f"({thresh_at_cat!r} Jy).  Set {floor_name} "
            "to the scaled threshold, or lower "
            "diffuse_subtraction_threshold_jy."
        )
    shown = " or ".join(
        f"{thresh!r} Jy at {freq / 1e6:.1f} MHz" for thresh, freq in scaled
    )
    raise ValueError(
        f"Threshold-chain violation: {floor_name}="
        f"{bright_catalog_flux_min_jy!r} Jy is above the diffuse subtraction "
        f"threshold of {threshold_jy:g} Jy scaled to the catalog's reference "
        f"({shown}, power law alpha={SYNCHROTRON_SPECTRAL_INDEX:+.2f}): sources "
        "between the two are removed from the map and missing from the "
        f"catalog. Set {floor_name} to the scaled threshold."
    )


def _check_confusion_frequency(
    bright_catalog_freqs_hz: tuple[float, ...], confusion_model: DNDSModel
) -> None:
    """The confusion band is defined at the catalog's reference frequency, and
    ``load_poisson_confusion`` only evaluates a dN/dS at its own calibration
    frequency, so the two must coincide (at one of the candidate frequencies;
    see :func:`_check_threshold_chain`)."""
    if not bright_catalog_freqs_hz or any(
        np.isclose(freq, confusion_model.reference_frequency_hz, rtol=0.0, atol=1.0)
        for freq in bright_catalog_freqs_hz
    ):
        return
    shown = " or ".join(f"{freq / 1e6:.3f}" for freq in bright_catalog_freqs_hz)
    raise ValueError(
        "confusion_flux_range_jy is defined at the bright catalog's "
        f"{shown} MHz reference frequency, but "
        f"confusion_dn_ds={confusion_model.name!r} is calibrated at "
        f"{confusion_model.reference_frequency_hz / 1e6:.3f} MHz. Pick a "
        "dN/dS preset calibrated at the catalog frequency, or a catalog "
        "whose reference frequency matches the preset (e.g. 'tgss' at "
        "150 MHz with 'intema2017_tgss_150mhz')."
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
        "confusion_spectral_index_bounds",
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
    bright_catalog_flux_min_jy: float,
    confusion_flux_range_jy: tuple[float, float] | None = None,
    confusion_dn_ds: str = "franzen2019_gleam_154mhz",
    confusion_spectral_index_dist: tuple[
        float, float
    ] = DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
    confusion_spectral_index_bounds: Literal["clip", "truncate"] | None = None,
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
        Extra keyword arguments forwarded to the diffuse loader. For the
        registered diffuse loaders (``diffuse_sky`` and its aliases,
        ``pysm3``) it must name ``output_frame`` (``"icrs"`` or
        ``"galactic"``): the recipe does not choose the map's frame. The
        bright catalog and the confusion layer are rasterized into the
        diffuse map's frame. ``working_nside`` may be given too.
    bright_catalogs
        One registered point-catalog loader name (despite the plural, exactly
        one catalog is loaded; several overlapping catalogs would need
        cross-match deduplication this recipe does not do). The catalog is
        loaded at ``flux_limit = bright_catalog_flux_min_jy``.
    bright_catalog_kwargs
        Extra keyword arguments forwarded to the bright-catalog loader. A
        VizieR catalog (the default ``gleam`` among them) needs
        ``{"vizier_host": ...}``, the VizieR server to ask, such as
        ``"vizier.cfa.harvard.edu"``; there is no default, and its absence is
        refused before any request. The other keyword arguments override what
        the recipe passes. Without ``region`` the recipe passes
        ``allow_full_catalog=True`` to a loader that has that guard (the VizieR
        catalogs), so the whole sky is loaded down to the flux floor (1,749
        GLEAM EGC rows at the 3.2944 Jy that tiles with ``haslam``, read from
        a recorded 3.0 Jy answer with the server's cut). An explicit
        ``allow_full_catalog``, ``max_rows`` or ``region`` here replaces that
        opt-in: ``{"allow_full_catalog": False}`` restores the loader's
        refusal, and ``{"max_rows": n}`` loads the first ``n`` rows the server
        returns (table order, not the brightest). A load that reaches ``n``
        declares no flux-completeness band, so the combination's disjointness
        check then fails: it raises under the default
        ``mixed_model_policy="error"``, warns under ``"warn"`` and passes under
        ``"allow"``. A VizieR ``max_rows`` of 0, a negative number or ``True``
        raises before any request, as do an unknown GLEAM ``catalog``, MALS or
        LoTSS ``release`` or RACS ``band``. A ``region`` here replaces
        ``region`` for the catalog alone, and the catalog layer's coverage is
        cut to the region it was loaded in; given only here, it leaves the
        diffuse layer whole-sky, and the result's coverage is the union the
        combination reports (whole-sky beside a whole-sky diffuse map).
    bright_catalog_flux_min_jy
        Flux floor (Jy) for the bright catalog at its native reference
        frequency, sent to the catalogue as its ``flux_limit``; required, with
        no default. For a template subtracted at one reference frequency it
        must equal the diffuse subtraction threshold scaled to that frequency
        with ``SYNCHROTRON_SPECTRAL_INDEX`` (to a relative 1e-12;
        ``scale_flux_power_law(2.0, 408e6, 200e6)``, 3.2943604304344283 Jy, for
        ``haslam``'s 2 Jy at 408 MHz and ``gleam``'s 200 MHz): a lower floor
        counts sources twice and a higher one loses them, and either raises,
        with the scaled threshold in the message, before any request when the
        registry states both the diffuse subtraction and the catalog's
        frequency. The floor also bounds
        the whole-sky download. A ``flux_limit`` (or ``flux_min``) in
        ``bright_catalog_kwargs`` replaces the floor sent to the loader, and
        that floor is held to the threshold chain too, before any request:

        - against the diffuse subtraction threshold, for a catalog that needs
          the network, under ``mixed_model_policy="error"``. The combination
          would refuse that catalogue after the download, under ``"error"``
          only (it warns under ``"warn"`` and passes under ``"allow"``).
        - against the confusion band, for any catalog: a band that does not
          reach the sent floor (a gap) or reaches above it (a double count)
          raises under ``"error"``, warns under ``"warn"`` and passes
          silently under ``"allow"``. The combination never compares the
          catalog with the confusion layer, so this rule is the recipe's own;
          at ``bright_catalog_flux_min_jy`` itself it raises under every
          policy.

        A floor that is not a finite number raises before any request.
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
    confusion_spectral_index_bounds
        ``"clip"`` or ``"truncate"``, the ``spectral_index_bounds`` of
        :func:`load_poisson_confusion`: required when a drawn index falls
        outside ``[-2.5, +0.5]``.
    frequencies
        Observation frequency grid (Hz).
    nside
        Output HEALPix nside.
    region
        Optional sky region restricting every loader. ``None`` (the default)
        builds the whole sky. Each layer's coverage is cut to the region its
        loader was called with (a ``region`` in ``bright_catalog_kwargs`` or
        ``diffuse_kwargs`` replaces this one for that layer); a region that
        holds every pixel of the coverage grid gives full-sky coverage. The
        combined sky's coverage is the region when ``bright_catalog_kwargs``
        and ``diffuse_kwargs`` give no other ``region`` (a sky circle,
        coordinate range or sky rectangle built from the same numbers counts as
        the same; a union only as the same object) and the diffuse loader
        declares full-sky coverage or a footprint containing the region's.
        Otherwise it is what the merge of the layers' footprints gives: their
        union (each catalogue's packaged survey footprint cut to its region),
        or ``UNKNOWN`` beside a catalog without a packaged survey footprint
        (``3c``) or when a ``provenance`` in ``diffuse_kwargs`` declares no
        coverage.
    include_cmb
        If True, the diffuse loader is asked to include the CMB directly.
        Only the pygdsm models accept it. ``"pysm3"`` refuses it: no PySM3
        preset carries the CMB monopole (``c1``-``c4`` are zero-mean
        anisotropy maps).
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
        Before any load or download: if a floor is not a finite number; if
        the bright catalogue's table, release or band is unknown; if the
        declared diffuse monopole convention fails the combination's monopole
        rule (``MEAN_SUBTRACTED`` beside the catalogue's absolute convention
        under every policy, ``UNKNOWN`` under ``mixed_model_policy="error"``).
        Also if the threshold chain is physically inconsistent, if the bright
        catalog states no frequency for its fluxes, if the diffuse template is
        not already scientifically prepared, or if confusion is requested with
        a non-smooth diffuse layer; also if the catalog would bring extended
        Gaussian sources, which the HEALPix output cannot hold.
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
    if not _is_finite_number(bright_catalog_flux_min_jy):
        raise ValueError(
            "bright_catalog_flux_min_jy must be a finite number of Jy, got "
            f"{bright_catalog_flux_min_jy!r}."
        )
    # Validate the preset before any (possibly network) loading.
    confusion_model = (
        resolve_dn_ds(confusion_dn_ds) if confusion_flux_range_jy is not None else None
    )

    # --- 1) Every check that needs no data, before any request ---
    _require_diffuse_output_frame(diffuse, diffuse_kwargs)
    resolved_catalog, catalog_kwargs, _ = _bright_catalog_request(
        bright_catalogs,
        bright_catalog_flux_min_jy,
        region=region,
        precision=precision,
        brightness_conversion=brightness_conversion,
        extra_kwargs=bright_catalog_kwargs,
    )
    # An unknown GLEAM catalog, MALS or LoTSS release or RACS band raises in
    # the first of these (``_vizier_catalog_key``, ``_declared_catalog_freqs_hz``).
    _reject_invalid_row_limit(resolved_catalog, catalog_kwargs)
    catalog_needs_network = bool(resolved_catalog.definition.network_services)
    declared_freqs = _declared_catalog_freqs_hz(resolved_catalog, catalog_kwargs)
    declared_diffuse = _declared_diffuse_provenance(diffuse, diffuse_kwargs)
    sent_floor = _sent_catalog_floor(bright_catalog_flux_min_jy, catalog_kwargs)
    # The diffuse rules of the chain at a sent floor: the combination refuses
    # such a network catalogue after the download only under "error", so it
    # is refused here before it. A local catalogue is loaded first and checked
    # by the combination's own rule (``_check_local_catalog_disjoint``).
    sent_diffuse_floor = (
        sent_floor if catalog_needs_network and mixed_model_policy == "error" else None
    )
    # Every VizieR and RACS load declares ABSOLUTE_NO_CMB (a point catalogue
    # carries no isotropic background); for another loader only its load tells.
    declared_catalog_monopole = (
        MonopoleConvention.ABSOLUTE_NO_CMB
        if _vizier_catalog_key(resolved_catalog, catalog_kwargs) is not None
        or resolved_catalog.canonical_name == "racs"
        else None
    )
    # The region each loader is called with (``*_kwargs`` replace the recipe's).
    catalog_region = catalog_kwargs.get("region")
    diffuse_region = (diffuse_kwargs or {}).get("region", region)

    def check_layers(
        freqs_hz: tuple[float, ...],
        diffuse_provenance: SkyProvenance | None,
        catalog_monopole: MonopoleConvention | None,
    ) -> None:
        if diffuse_provenance is not None:
            _require_scientific_diffuse_ready(
                diffuse_provenance,
                diffuse_name=diffuse,
                confusion_enabled=confusion_flux_range_jy is not None,
            )
            _check_layer_monopoles(
                diffuse_provenance,
                catalog_monopole,
                diffuse_name=diffuse,
                catalog_name=bright_catalogs,
                mixed_model_policy=mixed_model_policy,
                frequencies=freqs,
                precision=precision,
            )
        _check_threshold_chain(
            bright_catalog_flux_min_jy=bright_catalog_flux_min_jy,
            bright_catalog_freqs_hz=freqs_hz,
            confusion_flux_range_jy=confusion_flux_range_jy,
            diffuse_provenance=diffuse_provenance,
            diffuse_frequencies_hz=tuple(float(f) for f in freqs),
        )
        if sent_diffuse_floor is not None:
            # The confusion rules at a sent floor follow the policy instead
            # (``_check_sent_floor_confusion_band``), so they are left out here.
            _check_threshold_chain(
                bright_catalog_flux_min_jy=sent_diffuse_floor[1],
                floor_name=sent_diffuse_floor[0],
                bright_catalog_freqs_hz=freqs_hz,
                confusion_flux_range_jy=None,
                diffuse_provenance=diffuse_provenance,
                diffuse_frequencies_hz=tuple(float(f) for f in freqs),
            )
        if confusion_model is not None:
            _check_confusion_frequency(freqs_hz, confusion_model)

    check_layers(declared_freqs, declared_diffuse, declared_catalog_monopole)
    if sent_floor is not None and confusion_flux_range_jy is not None:
        _check_sent_floor_confusion_band(
            sent_floor,
            confusion_flux_range_jy=confusion_flux_range_jy,
            bright_catalog_freqs_hz=declared_freqs,
            mixed_model_policy=mixed_model_policy,
        )
    _reject_whole_sky_gaussian_catalog(
        bright_catalogs, resolved_catalog, catalog_kwargs
    )

    # --- 2) Bright catalog: one that needs no network before the diffuse map,
    # which may be downloaded; any other after it ---
    def load_catalog() -> tuple[SkyModel, float]:
        cat_sky = _load_bright_catalog(
            bright_catalogs,
            flux_min_jy=bright_catalog_flux_min_jy,
            region=region,
            precision=precision,
            brightness_conversion=brightness_conversion,
            extra_kwargs=bright_catalog_kwargs,
        )
        cat_sky = _apply_recipe_coverage(cat_sky, catalog_region)
        nu = cat_sky.provenance.flux_completeness_freq_hz or cat_sky.reference_frequency
        if nu is None or nu <= 0:
            raise ValueError(
                f"Bright catalog loader '{bright_catalogs}' states no frequency "
                "for its fluxes, so its "
                f"{bright_catalog_flux_min_jy:g} Jy floor cannot be compared with "
                "the diffuse and confusion layers. For 'test_sources' pass "
                "bright_catalog_kwargs={'reference_frequency_hz': ...}."
            )
        return cat_sky, float(nu)

    catalog: tuple[SkyModel, float] | None = None
    if not catalog_needs_network:
        catalog = load_catalog()
        check_layers(
            (catalog[1],),
            declared_diffuse,
            catalog[0].provenance.monopole_convention,
        )
        if declared_diffuse is not None and mixed_model_policy == "error":
            _check_local_catalog_disjoint(
                catalog[0],
                catalog_name=bright_catalogs,
                bright_catalog_flux_min_jy=bright_catalog_flux_min_jy,
                diffuse_name=diffuse,
                diffuse_provenance=declared_diffuse,
                frequencies=freqs,
                precision=precision,
            )

    # --- 3) Diffuse layer ---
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
    diffuse_sky = _apply_recipe_coverage(diffuse_sky, diffuse_region)
    if catalog is None:
        # What the diffuse load alone can tell, still before the download.
        check_layers(declared_freqs, diffuse_sky.provenance, declared_catalog_monopole)
        catalog = load_catalog()
    cat_sky, catalog_freq_hz = catalog
    check_layers(
        (catalog_freq_hz,),
        diffuse_sky.provenance,
        cat_sky.provenance.monopole_convention,
    )

    # --- 4) Poisson confusion layer ---
    confusion_skies: list[SkyModel] = []
    if confusion_flux_range_jy is not None and confusion_model is not None:
        conf_sky = load_poisson_confusion(
            flux_range_jy=tuple(confusion_flux_range_jy),
            reference_frequency=catalog_freq_hz,
            dn_ds=confusion_dn_ds,
            region=region,
            representation="point_sources",
            seed=seed,
            spectral_index_dist=confusion_spectral_index_dist,
            spectral_index_bounds=confusion_spectral_index_bounds,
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
    components = [diffuse_sky, cat_sky, *confusion_skies]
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

    layers_share_region = (
        region is not None
        and _same_region(catalog_region, region)
        and _same_region(diffuse_region, region)
    )
    if region is not None and layers_share_region:
        combined = _apply_combined_region_coverage(combined, diffuse_sky, region)
    return combined


__all__ = ["realistic_foreground_sky"]
