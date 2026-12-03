"""Stated catalogue conventions that reproduce the loaders' former defaults.

Every catalogue load now names its conventions, with no default. Tests that
exercise something else (a flux cut, a region, a repeat rule) state the values
the loaders used to pick on their own, so their expectations are unchanged:
:func:`stated` gives them for one catalogue key.
"""

from __future__ import annotations

from typing import Any

# The flux column each catalogue loaded before ``flux_quantity`` existed:
# GLEAM's ``Fpwide`` and VLSSr's ``Sp`` are peak columns, every other an
# integrated one. RACS loaded ``flux_peak``.
_FORMER_FLUX_QUANTITY = {
    "vlssr": "peak",
    "gleam_egc": "peak",
    "gleam_x_dr1": "peak",
    "gleam_x_dr2": "peak",
    "gleam_gal": "peak",
}


def stated(catalog_key: str) -> dict[str, Any]:
    """Keyword arguments stating ``catalog_key``'s former default conventions.

    ``catalog_key`` is a ``VIZIER_POINT_CATALOGS`` key or ``racs_<band>``.
    """
    if catalog_key.startswith("racs"):
        band = catalog_key.removeprefix("racs_") or "low"
        # The former RACS-Low table was a source table, RACS-Mid and -High
        # component tables.
        table = "sources" if band == "low" else "components"
        return {"flux_quantity": "peak", "table": table}
    return {"flux_quantity": _FORMER_FLUX_QUANTITY.get(catalog_key, "integrated")}


def former_flux(catalog_key: str) -> Any:
    """The flux column (``CatalogFluxColumn``) ``catalog_key`` used to load."""
    from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS

    entry = VIZIER_POINT_CATALOGS[catalog_key]
    return entry.resolve_flux(stated(catalog_key)["flux_quantity"])


def expected_notes(
    catalog_key: str,
    host: str,
    row_selection: str | None = None,
    *,
    reports: tuple[str, ...] = (),
) -> str:
    """The ``provenance.notes`` a load with :func:`stated` conventions writes:
    ``vizier/<key> (host=..., row_selection=..., <settings>)`` and then each
    load-time report."""
    flux = former_flux(catalog_key)
    details = [f"host={host}"]
    if row_selection is not None:
        details.append(f"row_selection={row_selection}")
    details.append(
        f"flux_quantity={stated(catalog_key)['flux_quantity']} ({flux.column})"
    )
    notes = f"vizier/{catalog_key} ({', '.join(details)})"
    for report in reports:
        notes += f"; {report}"
    return notes
