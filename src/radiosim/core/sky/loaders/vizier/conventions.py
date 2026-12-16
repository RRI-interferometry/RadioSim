"""The stated conventions of a catalogue load.

A catalogue load names each convention that changes what it loads: which flux
quantity a row's flux is (``flux_quantity``), and the others the catalogue
loaders take. None has a default; a load without one is refused with a
message naming the choices, and the values used are recorded in the loaded
model's ``provenance.notes``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

#: ``flux_quantity``: a source's integrated (total) flux density, or its peak
#: brightness per beam.
FluxQuantity = Literal["integrated", "peak"]

#: RACS ``table``: one row per source, or one row per fitted Gaussian
#: component.
RacsTableKind = Literal["sources", "components"]

#: ``source_sizes``: intrinsic (beam-deconvolved) Gaussian sizes, or points.
SourceSizes = Literal["intrinsic", "none"]

#: ``size_upper_limits``: an axis given only as an upper limit loads as 0,
#: half the limit, or the limit.
SizeUpperLimits = Literal["zero", "half", "limit"]

#: ``limit_sizes_with_angle``: a row whose axes are both only upper limits but
#: which has a position angle loads as a point or as the ellipse of its limits.
LimitSizesWithAngle = Literal["point", "ellipse"]

#: ``resolved_test``: how a beam-convolved row is judged resolved.
ResolvedTest = Literal["size_errors", "flux_ratio"]

#: ``spectral_index``: the published index, one stated index, or the
#: published index where it passes stated criteria.
SpectralIndexPolicy = Literal["catalogue", "fixed", "screened"]

#: ``flagged_pointings``: load or drop the rows of the pointings the
#: catalogue's authors flag (MALS DR1).
FlaggedPointings = Literal["include", "exclude"]

#: ``position_frame``: the frame a J2000 table's positions are read in.
PositionFrame = Literal["fk5", "icrs"]

#: ``linear_polarization``: the published polarization as Q and U, or none.
LinearPolarization = Literal["catalogue", "none"]

#: The spectral-index options, in signature order.
INDEX_OPTIONS = (
    "spectral_index",
    "fixed_spectral_index",
    "missing_spectral_index",
    "max_spectral_index_error",
    "min_signal_to_noise",
    "max_pointing_distance_arcmin",
)

#: The size options, in signature order.
SIZE_OPTIONS = (
    "source_sizes",
    "size_upper_limits",
    "limit_sizes_with_angle",
    "resolved_test",
    "resolved_error_multiple",
)


#: Every option :func:`keep_options` offers only where a catalogue has it.
_OPTIONAL_OPTIONS = (
    *SIZE_OPTIONS,
    *INDEX_OPTIONS,
    "position_frame",
    "linear_polarization",
)


def annotate_conventions(loader: Any) -> Any:
    """Set the real (not string) annotations of ``loader``'s convention
    keywords, which configuration validation reads through
    ``inspect.signature`` to check a YAML option before any download."""
    real = {
        "flux_limit": float | None,
        "flux_quantity": FluxQuantity | None,
        "position_frame": PositionFrame | None,
        "linear_polarization": LinearPolarization | None,
        "table": RacsTableKind | None,
        "coverage_noise_ratio": float | None,
        "load_duplicate_partners": bool,
        "source_sizes": SourceSizes | None,
        "size_upper_limits": SizeUpperLimits | None,
        "limit_sizes_with_angle": LimitSizesWithAngle | None,
        "resolved_test": ResolvedTest | None,
        "resolved_error_multiple": float | None,
        "spectral_index": SpectralIndexPolicy | None,
        "fixed_spectral_index": float | None,
        "missing_spectral_index": float | None,
        "max_spectral_index_error": float | None,
        "min_signal_to_noise": float | None,
        "max_pointing_distance_arcmin": float | None,
        "flagged_pointings": FlaggedPointings | None,
        "max_pointing_noise_ujy": float | None,
        "winner_noise_ratio": float | None,
    }
    for name, annotation in real.items():
        if name in loader.__annotations__:
            loader.__annotations__[name] = annotation
    return loader


__all__ = [
    "SIZE_OPTIONS",
    "LinearPolarization",
    "PositionFrame",
    "ResolvedTest",
    "SizeUpperLimits",
    "SourceSizes",
    "annotate_conventions",
    "INDEX_OPTIONS",
    "SpectralIndexPolicy",
    "keep_options",
    "pointing_option_messages",
    "position_frame_messages",
    "FlaggedPointings",
    "FluxQuantity",
    "RacsTableKind",
    "catalogue_entry_for_kind",
    "flux_limit_message",
    "missing_catalogue_options",
]


def keep_options(loader: Any, kept: Mapping[str, str]) -> Any:
    """Drop from ``loader``'s signature each size, spectral-index,
    position-frame and polarization option not in ``kept`` (a catalogue's config fields), so configuration
    validation offers exactly the options that apply to that catalogue."""
    import inspect

    signature = inspect.signature(loader)
    loader.__signature__ = signature.replace(
        parameters=[
            param
            for name, param in signature.parameters.items()
            if name not in _OPTIONAL_OPTIONS or name in kept
        ]
    )
    return loader


def catalogue_entry_for_kind(kind: str, options: Mapping[str, object]) -> Any:
    """The registry entry a source ``kind`` with ``options`` loads, or ``None``.

    ``kind`` is a registered loader name or alias: a VizieR catalogue key
    (``nvss``, ``mals_dr1``, ...), a family loader (``gleam``, ``mals``,
    ``lotss``) whose ``catalog`` or ``release`` option (or alias default)
    names the entry, or ``racs`` / a RACS alias. Any other kind gives
    ``None``.
    """
    from ...registry import RACS_CATALOGS, VIZIER_POINT_CATALOGS, loader_registry

    if kind in VIZIER_POINT_CATALOGS:
        return VIZIER_POINT_CATALOGS[kind]
    try:
        definition = loader_registry.definition(kind)
    except (KeyError, ValueError):
        return None
    defaults = dict(definition.alias_defaults.get(kind, {}))
    defaults.update(options)
    name = definition.name
    if name == "gleam":
        return VIZIER_POINT_CATALOGS.get(str(defaults.get("catalog", "gleam_egc")))
    if name in ("mals", "lotss"):
        release = str(defaults.get("release", "dr2")).lower()
        return VIZIER_POINT_CATALOGS.get(f"{name}_{release}")
    if name == "racs":
        return RACS_CATALOGS.get(str(defaults.get("band", "low")).lower())
    return None


def flux_limit_message(catalog: str, flux: Any, freq_mhz: float) -> str:
    """Why a load without ``flux_limit`` is refused: the column it would cut,
    at which frequency, how deep the catalogue goes, and an example."""
    depth = ""
    if flux is not None and flux.faintest is not None:
        depth = (
            f"; its smallest positive {flux.column} is {flux.faintest:g} {flux.unit}"
        )
    column = "" if flux is None else f" on {flux.column}"
    return (
        f"{catalog}: flux_limit is required, with no default: the flux cut in "
        f"Jy{column} at {freq_mhz:g} MHz{depth} (for example flux_limit=0.01)"
    )


def missing_catalogue_options(
    entry: Any, options: Mapping[str, object], *, exempt: tuple[str, ...] = ()
) -> list[str]:
    """Messages for each stated convention ``options`` lacks for ``entry``.

    Every catalogue load states ``flux_limit`` and ``flux_quantity``, and a
    VizieR J2000 table its ``position_frame``; a RACS
    load also states its ``table``, every load its spectral-index policy,
    and a catalogue with size columns its size choices (an option given
    where it does not apply is named too). ``exempt`` names options another part of
    the request supplies (the ``realistic_foreground`` recipe passes its own
    ``flux_limit``).
    """
    from ...registry import RacsCatalogEntry

    missing: list[str] = []
    if "flux_limit" not in exempt and options.get("flux_limit") is None:
        quantity = options.get("flux_quantity")
        flux = None
        if not isinstance(entry, RacsCatalogEntry) and quantity in entry.fluxes:
            flux = entry.fluxes[str(quantity)]
        missing.append(flux_limit_message(_catalog_label(entry), flux, entry.freq_mhz))
    quantity = options.get("flux_quantity")
    offered_quantities = _offered_quantities(entry)
    if quantity is None:
        offered = " or ".join(repr(q) for q in offered_quantities)
        missing.append(f"flux_quantity is required, with no default: give {offered}")
    elif quantity not in offered_quantities:
        missing.append(
            f"{_catalog_label(entry)} publishes no {quantity!r} flux: give "
            + " or ".join(repr(q) for q in offered_quantities)
        )
    selections = getattr(entry, "row_selections", {})
    if len(selections) > 1 and options.get("row_selection") is None:
        missing.append(
            "row_selection is required, with no default: give one of "
            + ", ".join(repr(name) for name in selections)
        )
    if isinstance(entry, RacsCatalogEntry) and options.get("table") is None:
        missing.append(
            "table is required, with no default: give 'sources' or 'components'"
        )
    from .spectral import index_option_messages

    missing.extend(
        index_option_messages(
            getattr(entry, "spectral_index", None),
            options,
            catalog=_catalog_label(entry),
        )
    )
    if not isinstance(entry, RacsCatalogEntry):
        missing.extend(position_frame_messages(entry, options))
        missing.extend(pointing_option_messages(entry, options))
        from .polarization import linear_polarization_messages
        from .sizes import size_option_messages

        missing.extend(
            size_option_messages(entry.sizes, options, catalog=_catalog_label(entry))
        )
        missing.extend(
            linear_polarization_messages(
                entry.polarization, options, catalog=_catalog_label(entry)
            )
        )
    return missing


def position_frame_messages(entry: Any, options: Mapping[str, object]) -> list[str]:
    """Why ``options`` do not state ``entry``'s ``position_frame``
    (:meth:`VizierCatalogEntry.resolve_position_frame`)."""
    try:
        entry.resolve_position_frame(options.get("position_frame"))
    except ValueError as error:
        return [str(error).removeprefix(f"{_catalog_label(entry)}: ")]
    return []


def pointing_option_messages(entry: Any, options: Mapping[str, object]) -> list[str]:
    """Why ``options`` do not state the pointing choices of ``entry``:
    ``flagged_pointings`` is required where the authors flag pointings (MALS
    DR1) and refused elsewhere, as is ``max_pointing_noise_ujy``;
    ``winner_noise_ratio`` applies where images have a noise (MALS)."""
    import math

    messages: list[str] = []
    flagged = options.get("flagged_pointings")
    label = _catalog_label(entry)
    if entry.flagged_images:
        if flagged is None:
            names = ", ".join(
                f"{image.name} ({image.flag}, {'/'.join(image.selections)})"
                for image in entry.flagged_images
            )
            messages.append(
                "flagged_pointings is required, with no default: give 'include' "
                "or 'exclude' for the pointings the authors flag in the loaded "
                f"window: {names}"
            )
        elif flagged not in ("include", "exclude"):
            messages.append(
                f"flagged_pointings must be 'include' or 'exclude', got {flagged!r}"
            )
    else:
        for name in ("flagged_pointings", "max_pointing_noise_ujy"):
            if options.get(name) is not None:
                messages.append(f"{label} flags no pointings, so {name} is refused")
    for name in ("max_pointing_noise_ujy", "winner_noise_ratio"):
        value = options.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int | float):
            messages.append(f"{name} must be a number, got {value!r}")
        elif not math.isfinite(float(value)) or float(value) <= 0.0:
            messages.append(f"{name} must be a finite positive number, got {value!r}")
    noisy = any(
        repeats is not None and bool(repeats.image_noise)
        for repeats in (
            entry.resolve_repeat_detections(name)
            for name in (entry.row_selections or {None: None})
        )
    )
    if options.get("winner_noise_ratio") is not None and not noisy:
        messages.append(f"{label} has no image noise, so winner_noise_ratio is refused")
    return messages


def _catalog_label(entry: Any) -> str:
    """How an error message names ``entry``."""
    from ...registry import RacsCatalogEntry

    if isinstance(entry, RacsCatalogEntry):
        return f"RACS ({entry.freq_mhz:g} MHz)"
    return f"Catalog {entry.vizier_id}"


def _offered_quantities(entry: Any) -> list[str]:
    """The flux quantities ``entry`` publishes (both RACS tables offer both)."""
    from ...registry import FLUX_QUANTITIES, RacsCatalogEntry

    if isinstance(entry, RacsCatalogEntry):
        return list(FLUX_QUANTITIES)
    return [q for q in FLUX_QUANTITIES if q in entry.fluxes]
