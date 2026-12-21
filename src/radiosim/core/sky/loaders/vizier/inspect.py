"""Inspection helpers: list catalogs and their metadata/column maps."""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from importlib import import_module
from typing import Any

from radiosim.utils.network import (
    http_error_status,
    http_status_text,
    require_service,
)
from radiosim.utils.vizier_host import validate_vizier_host

from ...registry import (
    CASDA_TAP_URL,
    RACS_CATALOGS,
    VIZIER_POINT_CATALOGS,
    CatalogFluxColumn,
)
from .core import (
    Vizier,
    _check_empty_answer,  # pyright: ignore[reportPrivateUsage]
    _VizierQueries,
)

logger = logging.getLogger(__name__)

# astroquery ships no type stubs: its TAP client enters as ``Any`` here.
TapPlus: Any = import_module("astroquery.utils.tap.core").TapPlus


def list_point_catalogs() -> dict[str, str]:
    """List available VizieR point-source catalogs with their descriptions.

    Returns
    -------
    dict[str, str]
        Mapping of catalog key to description string.

    Examples
    --------
    >>> catalogs = list_point_catalogs()
    >>> sorted(catalogs)
    ['3c', 'gleam_egc', 'gleam_gal', 'gleam_x_dr1', 'gleam_x_dr2', 'lotss_dr1',
     'lotss_dr2', 'mals_dr1', 'mals_dr2', 'nvss', 'sumss', 'tgss', 'vlass',
     'vlssr', 'wenss']
    >>> catalogs["nvss"].startswith("NVSS:")
    True
    """
    return {name: info.description for name, info in VIZIER_POINT_CATALOGS.items()}


def list_racs_catalogs() -> dict[str, str]:
    """List available RACS (Rapid ASKAP Continuum Survey) bands with their descriptions.

    Returns
    -------
    dict[str, str]
        Mapping of band name to description string.

    Examples
    --------
    >>> bands = list_racs_catalogs()
    >>> sorted(bands)
    ['high', 'low', 'mid']
    >>> bands["low"].startswith("RACS-Low DR1:")
    True
    """
    return {name: info.description for name, info in RACS_CATALOGS.items()}


def get_point_catalog_metadata(catalog_key: str) -> dict[str, Any]:
    """Get static metadata for a VizieR point-source catalog (no network).

    Returns all locally-stored metadata for the catalog without
    making any network calls. For live column queries from VizieR,
    use ``get_catalog_columns()`` instead.

    Parameters
    ----------
    catalog_key : str
        Key in ``VIZIER_POINT_CATALOGS`` (e.g. ``"gleam_egc"``, ``"nvss"``).
    vizier_host : str
        The VizieR server to ask, such as ``"vizier.cfa.harvard.edu"``;
        required, no default. The query and the availability check go there.

    Returns
    -------
    dict
        Keys:

        - ``"vizier_id"`` : str -- VizieR catalog identifier
        - ``"description"`` : str -- catalog description
        - ``"freq_mhz"`` : float -- survey reference frequency
        - ``"fluxes"`` : dict[str, dict] -- per ``flux_quantity``
          (``"integrated"``, ``"peak"``), the flux ``column``, its ``unit``
          and its ``fallback_column`` (or None)
        - ``"ra_col"`` : str -- RA column name
        - ``"dec_col"`` : str -- Dec column name
        - ``"spectral_index_col"`` : str or None -- published spectral index
          column (a load states its spectral-index policy; none is built in)
        - ``"spectral_index_error_col"`` : str or None -- its error column
        - ``"position_frames"`` : tuple[str, ...] -- the frames the positions
          may be read in; with more than one, a load states ``position_frame``

    Raises
    ------
    ValueError
        If ``catalog_key`` is not recognized.

    Examples
    --------
    >>> info = get_point_catalog_metadata("nvss")
    >>> print(info["freq_mhz"])
    1400.0
    >>> print(
    ...     info["fluxes"]["integrated"]["column"], info["fluxes"]["integrated"]["unit"]
    ... )
    S1.4 mJy
    """
    if catalog_key not in VIZIER_POINT_CATALOGS:
        raise ValueError(
            f"Unknown catalog key '{catalog_key}'. "
            f"Available: {sorted(VIZIER_POINT_CATALOGS.keys())}"
        )
    info = VIZIER_POINT_CATALOGS[catalog_key]
    return {
        "vizier_id": info.vizier_id,
        "description": info.description,
        "freq_mhz": info.freq_mhz,
        "fluxes": _flux_details(info.fluxes),
        "ra_col": info.ra_col,
        "dec_col": info.dec_col,
        "spectral_index_col": (
            None if info.spectral_index is None else info.spectral_index.column
        ),
        "spectral_index_error_col": (
            None if info.spectral_index is None else info.spectral_index.error_col
        ),
        "position_frames": info.position_frames,
    }


def get_racs_metadata(band: str) -> dict[str, Any]:
    """Get static metadata for a RACS catalog band (no network).

    Returns all locally-stored metadata for the RACS band without
    making any network calls. For live column queries from CASDA TAP,
    use ``get_racs_columns()`` instead.

    Parameters
    ----------
    band : str
        RACS band: ``"low"``, ``"mid"``, or ``"high"``.

    Returns
    -------
    dict
        Keys:

        - ``"description"`` : str -- band description
        - ``"freq_mhz"`` : float -- survey frequency
        - ``"tables"`` : dict[str, dict] -- per ``table`` (``"sources"``,
          ``"components"``), its CASDA ``tap_tables``, ``ra_col``,
          ``dec_col`` and ``fluxes`` (as in :func:`get_point_catalog_metadata`)

    Raises
    ------
    ValueError
        If ``band`` is not recognized.

    Examples
    --------
    >>> info = get_racs_metadata("low")
    >>> print(info["freq_mhz"])
    887.5
    """
    band = band.lower()
    if band not in RACS_CATALOGS:
        raise ValueError(
            f"Unknown RACS band '{band}'. Available: {sorted(RACS_CATALOGS.keys())}"
        )
    info = RACS_CATALOGS[band]
    return {
        "description": info.description,
        "freq_mhz": info.freq_mhz,
        "tables": {
            kind: {
                "tap_tables": table.tap_tables,
                "ra_col": table.ra_col,
                "dec_col": table.dec_col,
                "fluxes": _flux_details(table.fluxes),
            }
            for kind, table in info.tables.items()
        },
    }


def _flux_details(fluxes: Mapping[str, CatalogFluxColumn]) -> dict[str, Any]:
    """The flux columns of a catalogue by flux quantity, as plain values."""
    return {
        quantity: {
            "column": flux.column,
            "unit": flux.unit,
            "fallback_column": flux.fallback_column,
        }
        for quantity, flux in fluxes.items()
    }


@functools.lru_cache(maxsize=32)
def get_catalog_columns(catalog_key: str, *, vizier_host: str) -> dict[str, Any]:
    """Query VizieR for all available columns in a point-source catalog.

    Fetches one row from VizieR and returns the full list of column names
    along with metadata about which columns RadioSim uses. Column
    descriptions and units are extracted from VizieR's own metadata.

    Parameters
    ----------
    catalog_key : str
        Key in ``VIZIER_POINT_CATALOGS`` (e.g. ``"gleam_egc"``, ``"nvss"``).

    Returns
    -------
    dict
        Keys:

        - ``"columns"`` : list[str] -- all column names in the catalog
        - ``"column_details"`` : dict[str, dict] -- per-column metadata
          from VizieR with ``"description"`` and ``"unit"`` keys
        - ``"used_by_radiosim"`` : dict[str, str | None] -- columns used by
          RadioSim (``"ra"``, ``"dec"``, ``"flux"``, ``"spectral_index"``)
        - ``"vizier_id"`` : str -- VizieR catalog identifier
        - ``"freq_mhz"`` : float -- survey reference frequency
        - ``"flux_unit"`` : str -- unit of the flux column
        - ``"description"`` : str -- catalog description

    Raises
    ------
    RuntimeError
        If the VizieR query fails (network error or schema drift). The
        failure is not cached, so a later call retries cleanly.

    Examples
    --------
    Not executed: this function queries VizieR over the network, so it cannot
    run in the offline gate.

    .. code-block:: python

        info = get_catalog_columns("nvss", vizier_host="vizier.cfa.harvard.edu")
        print(info["columns"][:5])
        # ['recno', 'Field', 'Xpos', 'Ypos', 'NVSS']
        print(info["used_by_radiosim"])
        # {'ra': 'RAJ2000', 'dec': 'DEJ2000', 'flux': 'S1.4',
        #  'spectral_index': None}
        print(info["column_details"]["S1.4"]["unit"])
        # 'mJy'
    """
    if catalog_key not in VIZIER_POINT_CATALOGS:
        raise ValueError(
            f"Unknown catalog key '{catalog_key}'. "
            f"Available: {sorted(VIZIER_POINT_CATALOGS.keys())}"
        )

    info = VIZIER_POINT_CATALOGS[catalog_key]
    vizier_host = validate_vizier_host(vizier_host)

    # Built for the stated host, which the availability check probes too.
    v: _VizierQueries = Vizier(columns=["**"], row_limit=1, vizier_server=vizier_host)
    require_service(
        "vizier",
        f"query live columns for '{catalog_key}' from VizieR",
        host=vizier_host,
    )

    try:
        tables = v.get_catalogs(info.vizier_table)
        if not tables:
            # astroquery parses an HTTP error page to no tables too: the raw
            # repeat names the status or the server's error.
            _check_empty_answer(
                v.get_catalogs_async(info.vizier_table),
                vizier_table=info.vizier_table,
                columns=(),
            )
            raise RuntimeError(f"No tables returned from VizieR for '{catalog_key}'.")

        catalog = next(
            (t for t in tables if t.meta.get("name", "") == info.vizier_table), None
        )
        if catalog is None:
            raise RuntimeError(
                f"VizieR did not return the table {info.vizier_table!r} "
                f"for '{catalog_key}'."
            )

        columns = list(catalog.colnames)

        column_details = {}
        for col_name in columns:
            col = catalog.columns[col_name]
            column_details[col_name] = {
                "description": getattr(col, "description", None) or "",
                "unit": str(col.unit) if col.unit else None,
            }
    except Exception as e:
        # Raise (do not return an error dict): this function is @lru_cache'd,
        # and a cached error dict would permanently poison the cache after a
        # single transient network failure. A raised exception is not cached,
        # so the next call retries cleanly.
        # astroquery 0.4.11 raises requests' own HTTPError for an error status,
        # 0.4.10 hands the answer back and it is judged here: one wording for both.
        status = http_error_status(e)
        reason = (
            str(e) if status is None else f"VizieR answered {http_status_text(status)}"
        )
        raise RuntimeError(
            f"Failed to query VizieR columns for '{catalog_key}' from "
            f"{vizier_host}: {reason}"
        ) from e

    return {
        "columns": columns,
        "column_details": column_details,
        "used_by_radiosim": {
            "ra": info.ra_col,
            "dec": info.dec_col,
            "flux": {q: flux.columns for q, flux in info.fluxes.items()},
            "spectral_index": (
                None if info.spectral_index is None else info.spectral_index.column
            ),
        },
        "vizier_id": info.vizier_id,
        "freq_mhz": info.freq_mhz,
        "fluxes": _flux_details(info.fluxes),
        "description": info.description,
    }


@functools.lru_cache(maxsize=8)
def get_racs_columns(band: str) -> dict[str, Any]:
    """Query CASDA TAP for available columns in a RACS catalog.

    Parameters
    ----------
    band : str
        RACS band: ``"low"``, ``"mid"``, or ``"high"``.

    Returns
    -------
    dict
        Keys:

        - ``"columns"`` : dict[str, list[str]] -- per CASDA TAP table of the
          band (both ``table`` kinds), every column name
        - ``"column_details"`` : dict[str, dict] -- per TAP table, each
          column's description and unit
        - ``"used_by_radiosim"`` : dict[str, dict] -- per ``table`` kind, the
          position and flux columns RadioSim reads
        - ``"freq_mhz"`` : float -- survey frequency
        - ``"description"`` : str -- band description

    Raises
    ------
    RuntimeError
        If the CASDA TAP query fails. The failure is not cached.

    Examples
    --------
    Not executed: this function queries CASDA TAP over the network, so it
    cannot run in the offline gate.  ``get_racs_metadata("low")`` returns the
    same static fields with no network call.

    .. code-block:: python

        info = get_racs_columns("low")
        print(info["freq_mhz"])
        # 887.5
    """
    band = band.lower()
    if band not in RACS_CATALOGS:
        raise ValueError(
            f"Unknown RACS band '{band}'. Available: {sorted(RACS_CATALOGS.keys())}"
        )

    info = RACS_CATALOGS[band]

    require_service("casda", f"query live columns for RACS-{band} from CASDA")

    columns: dict[str, list[str]] = {}
    column_details: dict[str, dict[str, dict[str, Any]]] = {}
    try:
        tap = TapPlus(url=CASDA_TAP_URL)
        for kind in info.tables.values():
            for tap_table in kind.tap_tables:
                job = tap.launch_job(
                    f"SELECT column_name, description, unit "
                    f"FROM tap_schema.columns "
                    f"WHERE table_name='{tap_table}'"
                )
                result = job.get_results()
                columns[tap_table] = list(result["column_name"])
                column_details[tap_table] = {
                    str(row["column_name"]): {
                        "description": str(row["description"])
                        if row["description"]
                        else "",
                        "unit": str(row["unit"]) if row["unit"] else None,
                    }
                    for row in result
                }
    except Exception as e:
        # Raise rather than return a cached error dict (see get_catalog_columns).
        raise RuntimeError(
            f"Failed to query CASDA TAP columns for RACS-{band}: {e}"
        ) from e

    return {
        "columns": columns,
        "column_details": column_details,
        "used_by_radiosim": {
            kind: {
                "ra": table.ra_col,
                "dec": table.dec_col,
                "flux": {q: flux.column for q, flux in table.fluxes.items()},
            }
            for kind, table in info.tables.items()
        },
        "freq_mhz": info.freq_mhz,
        "description": info.description,
    }
