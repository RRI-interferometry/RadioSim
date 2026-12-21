"""RACS catalog loader (CASDA TAP-driven, separate from VizieR)."""

from __future__ import annotations

import logging
import re
from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np

from radiosim.utils.network import (
    http_error_status,
    http_status_text,
    require_service,
)

from ...operations.factories import create_empty, create_from_arrays
from ...operations.region import SkyRegion
from ...registry import (
    CASDA_TAP_URL,
    RACS_CATALOGS,
    loader_registry,
    racs_loader_registration,
    resolve_flux_column,
)
from ...support.region_filter import apply_point_region_filter
from ...support.server_region import coordinate_bounds
from .catalog_results import parse_tap_point_catalog_results
from .conventions import (
    FluxQuantity,
    RacsTableKind,
    SpectralIndexPolicy,
    annotate_conventions,
    flux_limit_message,
)
from .provenance import _build_point_catalog_provenance
from .spectral import assign_indices, index_report, resolve_index_rule

if TYPE_CHECKING:
    from radiosim.core.precision import PrecisionConfig

    from ...containers.model import SkyModel

logger = logging.getLogger(__name__)

# astroquery ships no type stubs: its TAP client enters as ``Any`` here.
TapPlus: Any = import_module("astroquery.utils.tap.core").TapPlus

# ADQL bare table/column identifiers: dotted alphanumerics with underscores.
# TAP does not support bound parameters for identifiers, so the only safe way
# to interpolate a table/column name is to validate it against a strict
# allowlist pattern before it can reach the query string.
_ADQL_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


def _validate_adql_identifier(identifier: str, *, kind: str) -> str:
    """Return *identifier* if it is a safe ADQL table/column name, else raise.

    Guards against ADQL injection through catalog-metadata identifiers: only
    dotted alphanumeric-with-underscore names are accepted (no quotes, spaces,
    parentheses, or statement separators).
    """
    if not isinstance(identifier, str) or not _ADQL_IDENTIFIER_RE.match(identifier):
        raise ValueError(
            f"Unsafe ADQL {kind} identifier {identifier!r}; expected a dotted "
            "alphanumeric/underscore name."
        )
    return identifier


def _adql_number(value: float) -> str:
    """Return a finite numeric *value* formatted as a safe ADQL literal."""
    num = float(value)
    if not np.isfinite(num):
        raise ValueError(f"Non-finite ADQL numeric literal: {value!r}.")
    return repr(num)


def _racs_region_predicate(region: SkyRegion, ra_col: str, dec_col: str) -> str:
    """ADQL predicate on the coordinate columns that contains ``region``.

    Each part of the region (sky circle, coordinate range or sky rectangle)
    becomes plain ``BETWEEN`` ranges on the
    same columns the loader trims on (:func:`coordinate_bounds`), with the
    right-ascension wrap at 0/360 written as two ranges, and the parts of a
    union are joined with ``OR``. No ADQL geometry (``BOX``, ``CIRCLE``) is
    sent, so the rows CASDA returns do not depend on how it defines one; the
    exact client-side trim decides membership.
    """
    parts: list[str] = []
    for sub in region._iter_atomic():
        bounds = coordinate_bounds(sub)
        part = (
            f"{dec_col} BETWEEN {_adql_number(bounds.dec_min_deg)} "
            f"AND {_adql_number(bounds.dec_max_deg)}"
        )
        if bounds.ra_ranges is not None:
            ra_part = " OR ".join(
                f"{ra_col} BETWEEN {_adql_number(lo)} AND {_adql_number(hi)}"
                for lo, hi in bounds.ra_ranges
            )
            part += f" AND ({ra_part})"
        parts.append(f"({part})")
    return " OR ".join(parts)


def _build_racs_adql(
    *,
    info: Any,
    tap_table: str,
    flux_col: str,
    max_rows: int,
    flux_limit_mjy: float,
    region: SkyRegion | None,
) -> str:
    """Assemble the RACS CASDA TAP query from validated identifiers/literals.

    All table and column names are validated against
    :data:`_ADQL_IDENTIFIER_RE`, and every numeric value is rendered through
    :func:`_adql_number`, so no raw caller- or metadata-supplied string is
    interpolated unchecked. A region becomes the coordinate ranges of
    :func:`_racs_region_predicate`.
    """
    ra_col = _validate_adql_identifier(info.ra_col, kind="column")
    dec_col = _validate_adql_identifier(info.dec_col, kind="column")
    flux_col = _validate_adql_identifier(flux_col, kind="column")
    tap_table = _validate_adql_identifier(tap_table, kind="table")

    top_n = int(max_rows)
    if top_n <= 0:
        raise ValueError(f"max_rows must be a positive integer, got {max_rows!r}.")

    adql = (
        f"SELECT TOP {top_n} "
        f"{ra_col}, {dec_col}, {flux_col} "
        f"FROM {tap_table} "
        f"WHERE {flux_col} >= {_adql_number(flux_limit_mjy)}"
    )
    if region is not None:
        adql += " AND (" + _racs_region_predicate(region, ra_col, dec_col) + ")"
    return adql


def _run_racs_tap_job(
    adql: str,
    *,
    table: str,
    region: SkyRegion | None,
    band: str | None = None,
) -> Any:
    """Run one CASDA TAP query and classify network/schema failures.

    A failure is raised as a ``RuntimeError`` naming the server, ``table`` and
    ``region`` (or "no region"), with the original error chained; a network
    error (the builtin ``ConnectionError`` and its subclasses included) is one
    of them. ``TypeError``, ``AttributeError`` and ``NameError`` are
    programming errors and pass through unchanged.
    """
    asked = f"{CASDA_TAP_URL}, table {table!r}, " + (
        "no region" if region is None else repr(region)
    )
    try:
        tap = TapPlus(url=CASDA_TAP_URL)
        job = tap.launch_job(adql)
        return job.get_results()
    except (TypeError, AttributeError, NameError):
        # Programming errors are not relabeled as a CASDA schema change.
        raise
    except Exception as e:
        label = "RACS" if band is None else f"RACS-{band}"
        status = http_error_status(e)
        if status is not None and status != 400:
            raise RuntimeError(
                f"Failed to fetch {label} from CASDA TAP ({asked}): the server "
                f"answered {http_status_text(status)}, not a result. The host is "
                f"reachable but did not serve the request; try again later. The "
                f"server's message: {e}"
            ) from e
        if status is not None:
            # A TAP server answers 400 to a query it cannot run, an unknown
            # table or column included.
            raise RuntimeError(
                f"Failed to fetch {label} from CASDA TAP ({asked}): the server "
                f"answered {http_status_text(status)}: it refused the query. The "
                f"CASDA schema may have changed -- please report at "
                f"https://github.com/RRI-interferometry/RadioSim/issues. The "
                f"server's message: {e}"
            ) from e
        raise RuntimeError(
            f"Failed to fetch {label} from CASDA TAP ({asked}): {e}\n"
            f"If this is a network issue, check your connection. "
            f"If the error persists, the CASDA schema may have changed -- "
            f"please report at https://github.com/RRI-interferometry/RadioSim/issues"
        ) from e


def racs_band(band: str) -> str:
    """The ``RACS_CATALOGS`` key of ``band`` (case ignored); an unknown band
    raises ``ValueError``.

    Needs no request, so a caller that loads later (the ``realistic_foreground``
    recipe) refuses the band before any download.
    """
    key = band.lower()
    if key not in RACS_CATALOGS:
        raise ValueError(
            f"Unknown RACS band '{key}'. Available: {sorted(RACS_CATALOGS.keys())}"
        )
    return key


@loader_registry.register_loader(
    "racs",
    **racs_loader_registration(
        config_fields=RACS_CATALOGS["low"].config_fields,
    ),
)
def load_racs(
    band: str = "low",
    flux_limit: float | None = None,
    max_rows: int = 1_000_000,
    brightness_conversion: str = "rayleigh-jeans",
    *,
    precision: PrecisionConfig,
    region: SkyRegion | None = None,
    table: RacsTableKind | None = None,
    flux_quantity: FluxQuantity | None = None,
    spectral_index: SpectralIndexPolicy | None = None,
    fixed_spectral_index: float | None = None,
    report_frequencies_hz: Any = None,
) -> SkyModel:  # noqa: F821
    """
    Load a RACS catalog via CASDA TAP (887.5 / 1367.5 / 1655.5 MHz).

    RACS (McConnell et al. 2020) is the Rapid ASKAP Continuum Survey. The
    rows come from CASDA's TAP service, from the ``AS110.`` tables the
    registry names (``RACS_CATALOGS[band].tables``).

    Parameters
    ----------
    band : str, default="low"
        Survey band: "low" (887.5 MHz), "mid" (1367.5 MHz), or
        "high" (1655.5 MHz).
    flux_limit : float
        Minimum flux density in Jy, on the ``flux_quantity`` column; required,
        with no default. Converted to the column's unit for the TAP query.
    max_rows : int, default=1_000_000
        Maximum rows to retrieve per TAP table (TOP N in ADQL). A query that
        returns this many rows may have left others out: the load then warns,
        says so in the provenance ``notes`` and declares no flux-completeness
        band.
    brightness_conversion : str, default="rayleigh-jeans"
        Conversion method: "planck" or "rayleigh-jeans".
    region : SkyRegion, optional
        Spatial constraint. The TAP query asks for declination and
        right-ascension ranges that contain the region with a margin
        (:func:`~radiosim.core.sky.support.server_region.coordinate_bounds`;
        a region crossing right ascension 0 is sent as two ranges), and
        :func:`~radiosim.core.sky.support.region_filter.apply_point_region_filter`
        alone decides which parsed rows are inside. ``max_rows`` also counts
        rows of those ranges outside the region.
    table : {"sources", "components"}
        Which catalogue the rows come from: one row per source, or one row
        per fitted Gaussian component. Required, with no default. RACS-Low
        DR1 holds each in two tables, outside and inside ``|b|`` = 5 deg, which
        cover disjoint sky; a load reads both.
    flux_quantity : {"integrated", "peak"}
        The integrated flux density (``total_flux_source`` /
        ``total_flux_gaussian`` for RACS-Low, ``total_flux`` for Mid and
        High) or the peak flux density (``peak_flux``). Required, with no
        default.
    spectral_index : {"fixed"}
        Required, with no default. RACS publishes no spectral index, so every
        row takes the stated ``fixed_spectral_index``.
    fixed_spectral_index : float
        The index of every row; required under ``spectral_index="fixed"``.
    report_frequencies_hz : array_like, optional
        The simulated frequencies; the load report gives the loaded total at
        the lowest of them.

    Returns
    -------
    SkyModel

    Raises
    ------
    ValueError
        If ``band`` is not "low", "mid", or "high", or ``table`` or
        ``flux_quantity`` is missing or not one of its values.
    """
    from ...containers.model import SkyModel

    band = racs_band(band)
    info = RACS_CATALOGS[band]
    tables = info.resolve_table(table)
    flux = resolve_flux_column(
        tables.fluxes, flux_quantity, catalog=f"RACS-{band} {table}"
    )
    if flux_limit is None:
        raise ValueError(flux_limit_message(f"RACS-{band}", flux, info.freq_mhz))
    # Convert the Jy threshold to the column's unit.
    flux_limit_native = flux_limit / flux.conversion_factor
    model_name = f"racs_{band}"
    index_rule = resolve_index_rule(
        None,
        catalog=f"RACS-{band}",
        options={
            "spectral_index": spectral_index,
            "fixed_spectral_index": fixed_spectral_index,
        },
    )
    settings = (
        f"table={table}",
        f"flux_quantity={flux_quantity} ({flux.column})",
        *index_rule.settings(),
    )

    logger.info(f"Fetching {info.description} via CASDA TAP")

    require_service("casda", f"download RACS-{band} catalog from CASDA")

    parts: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ] = []
    stopped_tables: list[str] = []
    for tap_table in tables.tap_tables:
        adql = _build_racs_adql(
            info=tables,
            tap_table=tap_table,
            flux_col=flux.column,
            max_rows=max_rows,
            flux_limit_mjy=flux_limit_native,
            region=region,
        )
        result = _run_racs_tap_job(adql, table=tap_table, region=region, band=band)
        if len(result) >= max_rows:
            stopped_tables.append(tap_table)
        parts.append(
            parse_tap_point_catalog_results(
                result,
                tables,
                flux_limit,
                flux=flux,
                catalog_label=f"RACS-{band}",
            )
        )
    row_limit_note: str | None = None
    if stopped_tables:
        row_limit_note = (
            f"CASDA stopped the query of {' and '.join(stopped_tables)} at "
            f"max_rows={max_rows}; the rows may not be a complete sample and an "
            "identical request may return others"
        )
        logger.warning(f"RACS-{band}: {row_limit_note}.")
    ra_arr = np.concatenate([part[0] for part in parts])
    dec_arr = np.concatenate([part[1] for part in parts])
    flux_arr = np.concatenate([part[2] for part in parts])
    source_name = _join_text([part[3] for part in parts])
    source_id = _join_text([part[4] for part in parts])

    freq_hz = info.freq_mhz * 1e6

    if region is not None and len(flux_arr) > 0:
        filtered = apply_point_region_filter(
            {
                "ra_rad": np.deg2rad(ra_arr),
                "dec_rad": np.deg2rad(dec_arr),
                "ra_deg": ra_arr,
                "dec_deg": dec_arr,
                "flux": flux_arr,
                "source_name": source_name,
                "source_id": source_id,
            },
            region,
        )
        ra_arr = filtered["ra_deg"]
        dec_arr = filtered["dec_deg"]
        flux_arr = filtered["flux"]
        source_name = filtered["source_name"]
        source_id = filtered["source_id"]

    n = len(flux_arr)
    logger.info(
        f"RACS-{band.upper()} loaded: {n:,} sources "
        f"(flux >= {flux_limit} Jy, freq={info.freq_mhz} MHz)"
    )

    if n == 0:
        provenance = _build_point_catalog_provenance(
            info=info,
            flux_limit_jy=flux_limit,
            flux_jy=None,
            catalog_key=f"racs_{band}",
            region=region,
            row_limit_note=row_limit_note,
            settings=settings,
        )
        return create_empty(
            model_name,
            brightness_conversion,
            precision=precision,
            reference_frequency=freq_hz,
            provenance=provenance,
        )

    ref_freq = np.full(n, freq_hz, dtype=np.float64)
    alpha, code, sigma = assign_indices(index_rule, {}, n)
    spectral_report = index_report(
        index_rule,
        alpha=alpha,
        code=code,
        sigma=sigma,
        flux_jy=np.asarray(flux_arr, dtype=np.float64),
        ref_freq_hz=ref_freq,
        report_frequencies_hz=report_frequencies_hz,
    )
    logger.info(f"RACS-{band}: {spectral_report}.")
    sky = create_from_arrays(
        ra_rad=SkyModel.deg_to_rad_at_precision(ra_arr, precision),
        dec_rad=SkyModel.deg_to_rad_at_precision(dec_arr, precision),
        flux=flux_arr,
        spectral_index=alpha,
        ref_freq=ref_freq,
        source_name=source_name,
        source_id=source_id,
        model_name=model_name,
        reference_frequency=freq_hz,
        brightness_conversion=brightness_conversion,
        precision=precision,
    )
    provenance = _build_point_catalog_provenance(
        info=info,
        flux_limit_jy=flux_limit,
        flux_jy=flux_arr,
        catalog_key=f"racs_{band}",
        region=region,
        row_limit_note=row_limit_note,
        settings=settings,
        reports=(spectral_report,),
    )
    return sky.replace(provenance=provenance)


annotate_conventions(load_racs)


def _join_text(columns: list[np.ndarray | None]) -> np.ndarray | None:
    """One text column from the parts of several tables, or ``None`` if a part
    has none (so a name never belongs to the wrong row)."""
    if any(column is None for column in columns):
        return None
    return np.concatenate([column for column in columns if column is not None])


# =========================================================================
# Listing helpers (module-level functions)
# =========================================================================
