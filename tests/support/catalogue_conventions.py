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
        # RACS loaded every index as 0 (the factory's default).
        return {
            "flux_quantity": "peak",
            "table": table,
            "spectral_index": "fixed",
            "fixed_spectral_index": 0.0,
        }
    conventions: dict[str, Any] = {
        "flux_quantity": _FORMER_FLUX_QUANTITY.get(catalog_key, "integrated")
    }
    if catalog_key != "3c":
        # The loaders read every J2000 position as ICRS (3C is FK4 alone).
        conventions["position_frame"] = "icrs"
    if catalog_key in _SIZE_CATALOGS:
        conventions["source_sizes"] = "none"
    if catalog_key == "nvss":
        # The loaders gave no source a polarization.
        conventions["linear_polarization"] = "none"
    conventions.update(former_index(catalog_key))
    if catalog_key == "mals_dr1":
        # The parent loaded every pointing's rows.
        conventions["flagged_pointings"] = "include"
    return conventions


# The index each catalogue loaded for a row without one (its registry
# ``default_spindex``): GLEAM -0.8 and MALS 0.0 behind their published index,
# every other catalogue -0.7 for every row.
_FORMER_MISSING_INDEX = {
    "gleam_egc": -0.8,
    "gleam_x_dr1": -0.8,
    "gleam_x_dr2": -0.8,
    "gleam_gal": -0.8,
    "mals_dr1": 0.0,
    "mals_dr2": 0.0,
}


def former_index(catalog_key: str) -> dict[str, Any]:
    """The spectral-index policy that reproduces ``catalog_key``'s former
    indices: its published index with the former missing-row value, or the
    former fixed -0.7."""
    if catalog_key in _FORMER_MISSING_INDEX:
        return {
            "spectral_index": "catalogue",
            "missing_spectral_index": _FORMER_MISSING_INDEX[catalog_key],
        }
    return {"spectral_index": "fixed", "fixed_spectral_index": -0.7}


def index_settings(catalog_key: str) -> list[str]:
    """The provenance settings :func:`former_index` writes."""
    policy = former_index(catalog_key)
    out = [f"spectral_index={policy['spectral_index']}"]
    if "fixed_spectral_index" in policy:
        out.append(f"fixed_spectral_index={policy['fixed_spectral_index']:g}")
    else:
        out.append(f"missing_spectral_index={policy['missing_spectral_index']:g}")
    return out


# The catalogues with size columns, which state ``source_sizes``. No stated
# value reproduces the former TGSS and NVSS sizes (the fitted, beam-including
# TGSS axes and the NVSS upper limits, both loaded as intrinsic sizes), so
# tests that exercise something else load points; tests of sizes state their
# own choices.
_SIZE_CATALOGS = ("tgss", "sumss", "nvss", "vlass", "lotss_dr1", "lotss_dr2")


def without_index_report(notes: str | None) -> str | None:
    """``notes`` without the spectral-index report every load ends with and
    the MALS pointing report (tested in ``test_sky_catalogue_spectral_index.py``
    and ``test_sky_mals_dr1_pointings.py``)."""
    if notes is None:
        return None
    return "; ".join(
        part
        for part in notes.split("; ")
        if not part.startswith(
            ("spectral index", "flagged_pointings=", "the noise rule")
        )
    )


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
    of ``reports``. A catalogue with an outer-flux report (MALS DR2) appends
    it after the settings; compare the part before the first ``"; "``."""
    from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS

    flux = former_flux(catalog_key)
    details = [f"host={host}"]
    if row_selection is not None:
        details.append(f"row_selection={row_selection}")
    details.append(
        f"flux_quantity={stated(catalog_key)['flux_quantity']} ({flux.column})"
    )
    if catalog_key != "3c":
        details.append("position_frame=icrs")
    if catalog_key in _SIZE_CATALOGS:
        details.append("source_sizes=none")
    if catalog_key == "nvss":
        details.append("linear_polarization=none")
    details.extend(index_settings(catalog_key))
    repeats = VIZIER_POINT_CATALOGS[catalog_key].resolve_repeat_detections(
        row_selection
    )
    if repeats is not None and repeats.claim_noise_ratio is not None:
        details.append(f"coverage_noise_ratio={repeats.claim_noise_ratio:g}")
    if repeats is not None and repeats.winner_noise_ratio is not None:
        details.append(f"winner_noise_ratio={repeats.winner_noise_ratio:g}")
    if catalog_key == "mals_dr1":
        details.append("flagged_pointings=include")
    notes = f"vizier/{catalog_key} ({', '.join(details)})"
    for report in reports:
        notes += f"; {report}"
    return notes


# The flux limit (Jy) each catalogue loaded with when none was given: the
# registry's ``default_flux_limit`` for the factory-built loaders (1.0 where
# it was unset), the family loaders' signature defaults, and RACS's 1.0.
_FORMER_FLUX_LIMIT = {
    "wenss": 0.1,
    "sumss": 0.008,
    "nvss": 0.0025,
    "vlass": 0.0025,
    "lotss_dr1": 0.001,
    "lotss_dr2": 0.001,
}


def former_flux_limit(catalog_key: str) -> float:
    """The flux limit (Jy) ``catalog_key`` used when none was given."""
    return _FORMER_FLUX_LIMIT.get(catalog_key, 1.0)


# The row selection each catalogue offering several used when none was named.
_FORMER_SELECTION = {
    "wenss": "sources",
    "vlass": "main_sample",
    "mals_dr1": "spw2",
    "mals_dr2": "real",
}


def former_selection(catalog_key: str) -> str | None:
    """The row selection ``catalog_key`` used when none was named (None for a
    catalogue without selections)."""
    return _FORMER_SELECTION.get(catalog_key)
