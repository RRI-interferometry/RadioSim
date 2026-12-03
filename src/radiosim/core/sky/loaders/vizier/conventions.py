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


def annotate_conventions(loader: Any) -> Any:
    """Set the real (not string) annotations of ``loader``'s convention
    keywords, which configuration validation reads through
    ``inspect.signature`` to check a YAML option before any download."""
    real = {"flux_quantity": FluxQuantity | None, "table": RacsTableKind | None}
    for name, annotation in real.items():
        if name in loader.__annotations__:
            loader.__annotations__[name] = annotation
    return loader


__all__ = [
    "annotate_conventions",
    "FluxQuantity",
    "RacsTableKind",
    "catalogue_entry_for_kind",
    "missing_catalogue_options",
]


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


def missing_catalogue_options(entry: Any, options: Mapping[str, object]) -> list[str]:
    """Messages for each stated convention ``options`` lacks for ``entry``.

    Every catalogue load states ``flux_quantity``; a RACS load also states
    its ``table``.
    """
    from ...registry import RacsCatalogEntry

    missing: list[str] = []
    if options.get("flux_quantity") is None:
        offered = " or ".join(repr(q) for q in _offered_quantities(entry))
        missing.append(f"flux_quantity is required, with no default: give {offered}")
    if isinstance(entry, RacsCatalogEntry) and options.get("table") is None:
        missing.append(
            "table is required, with no default: give 'sources' or 'components'"
        )
    return missing


def _offered_quantities(entry: Any) -> list[str]:
    """The flux quantities ``entry`` publishes (both RACS tables offer both)."""
    from ...registry import FLUX_QUANTITIES, RacsCatalogEntry

    if isinstance(entry, RacsCatalogEntry):
        return list(FLUX_QUANTITIES)
    return [q for q in FLUX_QUANTITIES if q in entry.fluxes]
