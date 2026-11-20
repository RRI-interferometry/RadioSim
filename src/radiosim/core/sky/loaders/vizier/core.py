"""Core VizieR loader: column extractors + the parametric loader function.

``_load_from_vizier_catalog`` is the heavy-lifting routine that every
public ``load_<catalog>`` wrapper delegates to. Catalog-specific
behaviour lives in this function's branches keyed off
``info = VIZIER_POINT_CATALOGS[catalog_key]``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol
from xml.etree import ElementTree

import astropy.units as u
import numpy as np
import numpy.typing as npt
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

from radiosim.utils.network import require_service

from ...operations.factories import create_empty, create_from_arrays
from ...operations.region import BoxRegion, ConeRegion, SkyRegion
from ...registry import VIZIER_POINT_CATALOGS, VizierCatalogEntry, VizierRowRule
from ...support.region_filter import (
    apply_point_region_filter,
    deduplicate_union_point_sources,
)
from .provenance import _build_point_catalog_provenance

if TYPE_CHECKING:
    from astropy.table import Table

    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky.containers.model import SkyModel

logger = logging.getLogger(__name__)


# =========================================================================
# Column extractors
# =========================================================================


def _extract_masked_column(
    catalog: Table,
    col_name: str,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Extract an astropy Table column as a plain ndarray, masked entries -> NaN.

    Uses ``np.ma.filled`` instead of ``np.array`` to avoid astropy's
    default fill_value (often 1e+20) silently replacing masked entries.

    Parameters
    ----------
    catalog : astropy.table.Table
        Source table (from VizieR or TAP query).
    col_name : str
        Column name to extract.
    dtype : numpy dtype
        Output dtype (default float64).

    Returns
    -------
    np.ndarray
        Plain (non-masked) array with NaN where values were masked or
        non-finite.
    """
    col = catalog[col_name]
    arr = np.ma.filled(np.ma.array(col), fill_value=np.nan).astype(dtype)
    # np.asarray strips astropy Column/Quantity wrappers (which carry units
    # like deg or mJy) down to a plain ndarray, preventing unit conflicts
    # when the caller multiplies by astropy units (e.g. * u.deg -> deg^2).
    arr = np.asarray(arr)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _table_name(table: object) -> str:
    """The VizieR name astroquery records in a parsed table's ``meta``."""
    meta = getattr(table, "meta", None)
    name = meta.get("name") if isinstance(meta, Mapping) else None
    return name if isinstance(name, str) else ""


def _select_table(tables: list[Table], info: VizierCatalogEntry) -> Table | None:
    """Return the table named exactly ``info.vizier_table``, or ``None``.

    The loader requests only that table; another table (a sibling of the same
    catalogue) is never read in its place. astroquery's ``TableList`` is a
    ``list`` of tables.
    """
    for table in tables:
        if _table_name(table) == info.vizier_table:
            return table
    return None


def _require_table(tables: list[Table], info: VizierCatalogEntry) -> Table:
    """The loader's table from a non-empty parsed answer; raise if it is absent."""
    table = _select_table(tables, info)
    if table is None:
        names = [_table_name(t) for t in tables]
        raise ValueError(
            f"VizieR answered with table(s) {names}, not the requested "
            f"table {info.vizier_table!r}"
        )
    return table


def _find_name_column(catalog: Table) -> str | None:
    """Best-effort lookup for a stable source-name column."""
    lowered = {name.lower(): name for name in catalog.colnames}
    exact = (
        "source_name",
        "sourcename",
        "component_name",
        "componentname",
        "name",
    )
    for candidate in exact:
        if candidate in lowered:
            return lowered[candidate]
    for name in catalog.colnames:
        if "name" in name.lower():
            return name
    return None


def _find_id_column(catalog: Table) -> str | None:
    """Best-effort lookup for a stable source-identifier column."""
    lowered = {name.lower(): name for name in catalog.colnames}
    exact = (
        "source_id",
        "sourceid",
        "component_id",
        "componentid",
        "objid",
        "id",
    )
    for candidate in exact:
        if candidate in lowered:
            return lowered[candidate]
    for name in catalog.colnames:
        low = name.lower()
        if low.endswith("_id") or low == "id":
            return name
    return None


def _extract_text_column(catalog: Table, col_name: str) -> np.ndarray:
    """Extract a text-like astropy column as a plain string ndarray."""
    return np.asarray(
        np.ma.filled(np.ma.array(catalog[col_name]), fill_value=""),
        dtype=str,
    )


@dataclass(frozen=True)
class _VizierSources:
    ra_rad: np.ndarray
    dec_rad: np.ndarray
    flux_jy: np.ndarray
    spectral_index: np.ndarray
    source_name: np.ndarray | None
    source_id: np.ndarray | None
    major_arcsec: np.ndarray | None
    minor_arcsec: np.ndarray | None
    pa_deg: np.ndarray | None

    @property
    def n_sources(self) -> int:
        return len(self.flux_jy)


def _empty_vizier_sources() -> _VizierSources:
    empty = np.array([], dtype=np.float64)
    return _VizierSources(
        ra_rad=empty,
        dec_rad=empty,
        flux_jy=empty,
        spectral_index=empty,
        source_name=None,
        source_id=None,
        major_arcsec=None,
        minor_arcsec=None,
        pa_deg=None,
    )


def _empty_vizier_sky(
    *,
    info: VizierCatalogEntry,
    catalog_key: str,
    flux_limit: float,
    brightness_conversion: str,
    precision: PrecisionConfig,
    region: SkyRegion | None,
    row_selection: str | None,
):
    provenance = _build_point_catalog_provenance(
        info=info,
        flux_limit_jy=flux_limit,
        flux_jy=None,
        catalog_key=catalog_key,
        region=region,
        row_selection=row_selection,
    )
    return create_empty(
        catalog_key,
        brightness_conversion,
        precision=precision,
        reference_frequency=info.freq_mhz * 1e6,
        provenance=provenance,
    )


_UNKNOWN_COLUMN = re.compile(
    r"Column '(?P<column>[^']+)' unknown in '(?P<table>[^']+)'"
)
_BAD_CONSTRAINT = re.compile(
    r'Bad col/cst "(?P<column>[^="]+)=.*", table: (?P<table>\S+)'
)


@dataclass(frozen=True)
class _VizierAnswer:
    """What one raw VizieR answer says about itself."""

    errors: tuple[str, ...]
    unknown_columns: tuple[str, ...]
    has_rows: bool
    other_tables_with_rows: tuple[str, ...] = ()


def _local_name(tag: str) -> str:
    """An XML tag without its namespace."""
    return tag.rsplit("}", 1)[-1]


def _read_vizier_answer(
    status_code: int,
    content: bytes,
    *,
    vizier_table: str,
    columns: tuple[str, ...],
) -> _VizierAnswer:
    """Read one raw VizieR answer for the table ``vizier_table``.

    ``errors`` lists why the answer is a failure: an HTTP status other than
    200, a body that is not a VOTable, an ``INFO`` named ``Error``, or
    ``QUERY_STATUS="ERROR"``. ``unknown_columns`` lists the requested or
    constrained ``columns`` that VizieR warns it does not know in
    ``vizier_table`` itself (``Column 'X' unknown in 'T'`` or ``Bad col/cst
    "X=...", table: T``; VizieR ignores an unknown constraint rather than
    failing); a warning about any other table is not about the loader's
    columns. ``has_rows`` is true when the ``TABLE`` named ``vizier_table``
    holds a row (``TR``) or a binary ``STREAM``; ``other_tables_with_rows``
    names any other ``TABLE`` (a nameless one as ``""``) that holds rows.
    """
    if status_code != 200:
        return _VizierAnswer((f"HTTP status {status_code}",), (), False)
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError as exc:
        return _VizierAnswer((f"the answer is not a VOTable ({exc})",), (), False)
    if _local_name(root.tag) != "VOTABLE":
        return _VizierAnswer(
            (f"the answer is not a VOTable (root element {root.tag!r})",), (), False
        )
    errors: list[str] = []
    unknown: set[str] = set()
    has_rows = False
    other_tables_with_rows: list[str] = []
    for element in root.iter():
        tag = _local_name(element.tag)
        if tag == "TABLE":
            if any(_local_name(d.tag) in {"TR", "STREAM"} for d in element.iter()):
                name = element.get("name", "")
                if name == vizier_table:
                    has_rows = True
                else:
                    other_tables_with_rows.append(name)
            continue
        if tag != "INFO":
            continue
        name = element.get("name", "")
        value = element.get("value", "")
        if name.lower() == "error" or (
            name == "QUERY_STATUS" and value.upper() == "ERROR"
        ):
            errors.append(value.strip() or "(no message)")
        elif name.lower() == "warning":
            match = _UNKNOWN_COLUMN.search(value) or _BAD_CONSTRAINT.search(value)
            if match is not None and match["table"] == vizier_table:
                unknown.add(match["column"])
    return _VizierAnswer(
        tuple(errors),
        tuple(column for column in columns if column in unknown),
        has_rows,
        tuple(other_tables_with_rows),
    )


def _check_empty_answer(
    response: object, *, vizier_table: str, columns: tuple[str, ...]
) -> None:
    """Accept the raw repeat of a query that came back empty, or raise.

    The repeat is accepted only if it is, on its own, a valid VOTable with no
    error, no unknown column in the table read, and no rows. A repeat with
    rows means the first answer (which astroquery parsed to nothing) was a
    different answer, typically a failed request, so it raises too.
    """
    status_code = getattr(response, "status_code", None)
    content = getattr(response, "content", None)
    if not isinstance(status_code, int) or not isinstance(content, bytes):
        raise ValueError("VizieR returned no HTTP response")
    answer = _read_vizier_answer(
        status_code, content, vizier_table=vizier_table, columns=columns
    )
    if answer.errors:
        raise ValueError("VizieR reported: " + "; ".join(answer.errors))
    if answer.unknown_columns:
        raise ValueError(
            "VizieR does not know column(s) "
            + ", ".join(repr(column) for column in answer.unknown_columns)
        )
    if answer.other_tables_with_rows:
        raise ValueError(
            "VizieR answered with rows from table(s) "
            f"{list(answer.other_tables_with_rows)}, not only the requested "
            f"table {vizier_table!r}"
        )
    if answer.has_rows:
        raise ValueError(
            "VizieR's first answer held no rows but a repeat of the same query "
            "does, so the first answer was probably a failed request; retry"
        )


class _VizierQueries(Protocol):
    """The part of an ``astroquery`` ``Vizier`` instance the loader uses.

    astroquery generates the parsing methods at run time, so they are
    declared here with the arguments the loader passes.
    """

    column_filters: dict[str, str]

    def query_region(
        self,
        coordinates: SkyCoord,
        *,
        catalog: list[str],
        radius: u.Quantity | None = None,
        width: u.Quantity | None = None,
        height: u.Quantity | None = None,
    ) -> list[Table]: ...

    def query_region_async(
        self,
        coordinates: SkyCoord,
        *,
        catalog: list[str],
        radius: u.Quantity | None = None,
        width: u.Quantity | None = None,
        height: u.Quantity | None = None,
    ) -> object: ...

    def get_catalogs(self, catalog: str) -> list[Table]: ...

    def get_catalogs_async(self, catalog: str) -> object: ...


def _query_vizier_region(
    v: _VizierQueries, sub: SkyRegion, vizier_table: str, *, raw: bool
) -> object:
    """One cone or box query; ``raw`` returns the HTTP response instead."""
    query = v.query_region_async if raw else v.query_region
    if isinstance(sub, ConeRegion):
        return query(sub.center, radius=sub.radius, catalog=[vizier_table])
    if isinstance(sub, BoxRegion):
        return query(
            sub.center,
            width=sub.width,
            height=sub.height,
            catalog=[vizier_table],
        )
    raise TypeError(f"VizieR queries take cone or box regions, not {sub!r}")


def _fetch_vizier_catalog(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    flux_limit: float,
    region: SkyRegion | None,
    max_rows: int | None,
    allow_full_catalog: bool,
    row_rules: tuple[VizierRowRule, ...],
) -> Table | None:
    """Fetch the rows VizieR selects from ``info.vizier_table``, or ``None``.

    Only the registry's one table is requested, so an answer never mixes in a
    sibling table of the same catalogue, and only a table of exactly that name
    is read. Each query is first made through astroquery's parsing call; an
    answer with rows is used exactly as it comes back. Astroquery parses a
    failed answer (HTTP error, outage page, error VOTable) to the same empty
    list as a genuine "no row matches", so a query that comes back empty is
    repeated raw and judged on that repeat alone (:func:`_check_empty_answer`).

    Invariant: ``None`` is returned, and a sub-cone of a union is skipped, only
    if one single VizieR answer was an HTTP 200 VOTable with no error, no
    warning that a requested or constrained column is unknown in
    ``info.vizier_table``, no row in that table, and no row in any other
    table. Every other sequence of answers either yields that table's rows
    from one answer or raises.
    """
    if region is None and max_rows is None and not allow_full_catalog:
        raise ValueError(
            f"Catalog '{catalog_key}' requires region=..., max_rows=..., or "
            "allow_full_catalog=True before downloading from VizieR."
        )

    logger.info(f"Fetching {info.description}")
    require_service("vizier", f"download catalog '{catalog_key}' from VizieR")
    logger.info("Downloading from VizieR...")

    try:
        needed_cols = [info.ra_col, info.dec_col, info.flux_col]
        if info.spindex_col:
            needed_cols.append(info.spindex_col)
        if info.major_col:
            needed_cols.extend([info.major_col, info.minor_col, info.pa_col])
        needed_cols.extend(rule.column for rule in row_rules)
        v: _VizierQueries = Vizier(columns=needed_cols, row_limit=max_rows or -1)

        limit_in_catalog_units = flux_limit / info.flux_unit_conversion_factor
        # The row rules go to the server with the flux cut, so ``row_limit``
        # (``max_rows``) counts rows that pass every rule, not rows that are
        # discarded afterwards.
        v.column_filters = {
            info.flux_col: f">={limit_in_catalog_units}",
            **{rule.column: rule.vizier_constraint for rule in row_rules},
        }
        checked_columns = tuple(dict.fromkeys([*needed_cols, *v.column_filters]))

        if region is not None:
            from astropy.table import vstack

            all_tables = []
            atomic_regions = region._iter_atomic()
            for sub in atomic_regions:
                tables = _query_vizier_region(v, sub, info.vizier_table, raw=False)
                if tables:
                    all_tables.append(_require_table(tables, info))
                else:
                    # An errored sub-cone raises; only a genuinely empty one
                    # is skipped.
                    _check_empty_answer(
                        _query_vizier_region(v, sub, info.vizier_table, raw=True),
                        vizier_table=info.vizier_table,
                        columns=checked_columns,
                    )
            if not all_tables:
                return None
            return vstack(all_tables) if len(all_tables) > 1 else all_tables[0]

        tables = v.get_catalogs(info.vizier_table)
        if not tables:
            _check_empty_answer(
                v.get_catalogs_async(info.vizier_table),
                vizier_table=info.vizier_table,
                columns=checked_columns,
            )
            return None
        return _require_table(tables, info)
    except (ConnectionError, TypeError, AttributeError, NameError):
        # Network errors propagate as-is; programming errors (TypeError/
        # AttributeError/NameError) are NOT relabeled as "schema may have
        # changed" — they should surface as the real bug they are.
        raise
    except Exception as e:
        raise RuntimeError(
            f"Failed to fetch catalog '{catalog_key}' from VizieR: {e}\n"
            f"If this is a network issue, check your connection. "
            f"If the error persists, the VizieR schema may have changed -- "
            f"please report at https://github.com/RRI-interferometry/RadioSim/issues"
        ) from e


class _NamedColumns(Protocol):
    """What :func:`_row_rule_mask` needs of a table: its length and columns."""

    def __len__(self) -> int: ...

    def __getitem__(self, name: str, /) -> object: ...


def _row_rule_mask(
    *,
    catalog_key: str,
    catalog: _NamedColumns,
    row_rules: tuple[VizierRowRule, ...],
) -> npt.NDArray[np.bool_]:
    """Rows of *catalog* that satisfy every row rule (masked flags fail)."""
    keep = np.ones(len(catalog), dtype=np.bool_)
    for rule in row_rules:
        try:
            column = catalog[rule.column]
        except KeyError as exc:
            raise RuntimeError(
                f"Catalog '{catalog_key}': VizieR returned no {rule.column!r} "
                f"column, which the row rule '{rule.description}' needs. "
                "The VizieR schema may have changed."
            ) from exc
        # A masked flag cannot show that its row passes. Flag columns are
        # integers, which cannot take the NaN fill other columns use, so the
        # mask of an astropy MaskedColumn (a numpy MaskedArray) is read here.
        passes = np.isin(np.asarray(column), rule.keep_values)
        if isinstance(column, np.ma.MaskedArray):
            masked = np.asarray(column.mask, dtype=np.bool_)
            passes &= ~np.broadcast_to(masked, passes.shape)
        keep &= passes
    n_rejected = int(np.count_nonzero(~keep))
    if n_rejected:
        logger.warning(
            f"{catalog_key.upper()}: VizieR returned {n_rejected:,} row(s) that "
            "fail the catalog's row rules; they are dropped here, but max_rows "
            "may then have counted them."
        )
    return keep


def _extract_vizier_sources(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    catalog: Table,
    flux_limit: float,
    row_rules: tuple[VizierRowRule, ...],
) -> _VizierSources:
    n_rows = len(catalog)
    logger.info(f"Downloaded {n_rows:,} rows, processing...")

    if n_rows > 1_000_000:
        logger.warning(
            f"Catalog '{catalog_key}' has {n_rows:,} rows. "
            "This may require significant memory. "
            "Consider increasing flux_limit to reduce the source count."
        )

    is_sexagesimal = info.coords_sexagesimal
    coord_frame = info.coord_frame

    if not is_sexagesimal and len(catalog) > 0:
        sample_ra = catalog[0][info.ra_col]
        if isinstance(sample_ra, (str, np.str_)):
            try:
                float(sample_ra)
            except ValueError:
                is_sexagesimal = True
                logger.debug(f"{catalog_key}: auto-detected sexagesimal coordinates")

    flux_raw = _extract_masked_column(catalog, info.flux_col)
    flux_jy_raw = flux_raw * info.flux_unit_conversion_factor
    flux_valid = np.isfinite(flux_jy_raw) & (flux_jy_raw >= flux_limit)
    if row_rules:
        flux_valid &= _row_rule_mask(
            catalog_key=catalog_key, catalog=catalog, row_rules=row_rules
        )

    if not np.any(flux_valid):
        logger.info(
            f"{catalog_key.upper()}: no sources above flux limit {flux_limit} Jy"
            + (" that pass the catalog's row rules" if row_rules else "")
        )
        return _empty_vizier_sources()

    if is_sexagesimal:
        ra_strs = [str(value) for value in catalog[info.ra_col][flux_valid]]
        dec_strs = [str(value) for value in catalog[info.dec_col][flux_valid]]
        sc = SkyCoord(ra_strs, dec_strs, unit=(u.hourangle, u.deg), frame=coord_frame)
    else:
        ra_raw = _extract_masked_column(catalog, info.ra_col)
        dec_raw = _extract_masked_column(catalog, info.dec_col)
        coord_ok = flux_valid & np.isfinite(ra_raw) & np.isfinite(dec_raw)
        sc = SkyCoord(
            ra=ra_raw[coord_ok] * u.deg,
            dec=dec_raw[coord_ok] * u.deg,
            frame=coord_frame,
        )
        flux_valid = coord_ok

    if coord_frame != "icrs":
        sc = sc.icrs

    flux_jy = flux_jy_raw[flux_valid]
    n = len(flux_jy)
    if n == 0:
        return _empty_vizier_sources()

    valid_indices = np.where(flux_valid)[0]
    alpha_arr = np.full(n, info.default_spindex, dtype=np.float64)
    name_col = _find_name_column(catalog)
    source_name = (
        _extract_text_column(catalog, name_col)[valid_indices]
        if name_col is not None
        else None
    )
    id_col = _find_id_column(catalog)
    source_id = (
        _extract_text_column(catalog, id_col)[valid_indices]
        if id_col is not None
        else None
    )
    if source_id is None and source_name is not None:
        source_id = source_name.copy()

    if info.spindex_col and info.spindex_col in catalog.colnames:
        spindex_raw = _extract_masked_column(catalog, info.spindex_col)
        spindex_valid = spindex_raw[valid_indices]
        finite_mask = np.isfinite(spindex_valid)
        alpha_arr[finite_mask] = spindex_valid[finite_mask]

    gauss_major = None
    gauss_minor = None
    gauss_pa = None
    if (
        info.major_col
        and info.minor_col
        and info.pa_col
        and info.major_col in catalog.colnames
    ):
        raw_maj = _extract_masked_column(catalog, info.major_col)[valid_indices]
        raw_min = _extract_masked_column(catalog, info.minor_col)[valid_indices]
        raw_pa = _extract_masked_column(catalog, info.pa_col)[valid_indices]
        gauss_major = np.where(np.isfinite(raw_maj), raw_maj, 0.0)
        gauss_minor = np.where(np.isfinite(raw_min), raw_min, 0.0)
        gauss_pa = np.where(np.isfinite(raw_pa), raw_pa, 0.0)

    return _VizierSources(
        ra_rad=sc.ra.rad,
        dec_rad=sc.dec.rad,
        flux_jy=flux_jy,
        spectral_index=alpha_arr,
        source_name=source_name,
        source_id=source_id,
        major_arcsec=gauss_major,
        minor_arcsec=gauss_minor,
        pa_deg=gauss_pa,
    )


def _apply_region_and_dedup(
    *,
    sources: _VizierSources,
    region: SkyRegion | None,
) -> _VizierSources:
    if region is None or sources.n_sources == 0:
        return sources

    filtered = apply_point_region_filter(
        {
            "ra_rad": sources.ra_rad,
            "dec_rad": sources.dec_rad,
            "flux_jy": sources.flux_jy,
            "spectral_index": sources.spectral_index,
            "source_name": sources.source_name,
            "source_id": sources.source_id,
            "major_arcsec": sources.major_arcsec,
            "minor_arcsec": sources.minor_arcsec,
            "pa_deg": sources.pa_deg,
        },
        region,
    )
    if len(region._iter_atomic()) > 1:
        filtered = deduplicate_union_point_sources(filtered)

    return _VizierSources(
        ra_rad=filtered["ra_rad"],
        dec_rad=filtered["dec_rad"],
        flux_jy=filtered["flux_jy"],
        spectral_index=filtered["spectral_index"],
        source_name=filtered["source_name"],
        source_id=filtered["source_id"],
        major_arcsec=filtered["major_arcsec"],
        minor_arcsec=filtered["minor_arcsec"],
        pa_deg=filtered["pa_deg"],
    )


# =========================================================================
# Core VizieR loader (module-level function)
# =========================================================================


def _warn_empty_load(
    *,
    catalog_key: str,
    region: SkyRegion | None,
    flux_limit: float,
    row_selection: str | None,
    reason: str,
) -> None:
    """Warn that a load gave zero sources, so a zero-visibility run is not silent."""
    logger.warning(
        f"Catalog '{catalog_key}' loaded 0 sources ({reason}): "
        f"region={region!r}, flux_limit={flux_limit} Jy, "
        f"row_selection={row_selection}. A sky made only of empty models "
        "simulates to zero visibilities."
    )


def _load_from_vizier_catalog(
    catalog_key: str,
    flux_limit: float = 1.0,
    brightness_conversion: str = "rayleigh-jeans",
    *,
    precision: PrecisionConfig,
    region: SkyRegion | None = None,
    max_rows: int | None = None,
    allow_full_catalog: bool = False,
    row_selection: str | None = None,
) -> SkyModel:
    """
    Load a point-source catalog from VizieR using unified metadata.

    This private helper is called by all public load_*() VizieR wrappers.
    It handles flux unit conversion (mJy->Jy), coordinate parsing
    (decimal/sexagesimal, ICRS/FK4), and spectral index extraction.

    Parameters
    ----------
    catalog_key : str
        Key into ``VIZIER_POINT_CATALOGS`` (e.g. "vlssr", "nvss").
    flux_limit : float, default=1.0
        Minimum flux density in Jy; rows below this are skipped.
    brightness_conversion : str, default="rayleigh-jeans"
        Conversion method: "planck" or "rayleigh-jeans".
    region : SkyRegion, optional
        If given, only sources inside this sky region are loaded.
        Uses VizieR ``query_region()`` for server-side spatial
        filtering, then applies a client-side trim via
        :func:`~radiosim.core.sky.support.region_filter.apply_point_region_filter`
        (and union deduplication when the region is a multi-cone union).
    max_rows : int, optional
        Maximum number of rows VizieR returns per query. The flux cut and the
        catalog's row rules are applied by the server first, so this limits
        rows that will be loaded.
    row_selection : str, optional
        Name of one of the catalog's ``row_selections`` (registry metadata);
        ``None`` uses its ``default_row_selection``. A catalog's
        ``required_row_rules`` (e.g. VLASS's duplicate rule) always apply.
        Catalogs without named selections accept only ``None``.

    Returns
    -------
    SkyModel
        Sky model with loaded point sources.

    Raises
    ------
    ValueError
        If ``catalog_key`` is not in ``VIZIER_POINT_CATALOGS``.
    """
    if catalog_key not in VIZIER_POINT_CATALOGS:
        raise ValueError(
            f"Unknown VizieR catalog key '{catalog_key}'. "
            f"Available: {sorted(VIZIER_POINT_CATALOGS.keys())}"
        )

    info = VIZIER_POINT_CATALOGS[catalog_key]
    row_rules = info.resolve_row_rules(row_selection)
    resolved_selection = (
        (row_selection or info.default_row_selection) if info.row_selections else None
    )
    catalog = _fetch_vizier_catalog(
        catalog_key=catalog_key,
        info=info,
        flux_limit=flux_limit,
        region=region,
        max_rows=max_rows,
        allow_full_catalog=allow_full_catalog,
        row_rules=row_rules,
    )
    if catalog is None:
        _warn_empty_load(
            catalog_key=catalog_key,
            region=region,
            flux_limit=flux_limit,
            row_selection=resolved_selection,
            reason="VizieR selected no row",
        )
        return _empty_vizier_sky(
            info=info,
            catalog_key=catalog_key,
            flux_limit=flux_limit,
            brightness_conversion=brightness_conversion,
            precision=precision,
            region=region,
            row_selection=resolved_selection,
        )
    sources = _extract_vizier_sources(
        catalog_key=catalog_key,
        info=info,
        catalog=catalog,
        flux_limit=flux_limit,
        row_rules=row_rules,
    )
    sources = _apply_region_and_dedup(sources=sources, region=region)

    if sources.n_sources == 0:
        _warn_empty_load(
            catalog_key=catalog_key,
            region=region,
            flux_limit=flux_limit,
            row_selection=resolved_selection,
            reason="no fetched row passed the flux limit, row rules and region",
        )
        return _empty_vizier_sky(
            info=info,
            catalog_key=catalog_key,
            flux_limit=flux_limit,
            brightness_conversion=brightness_conversion,
            precision=precision,
            region=region,
            row_selection=resolved_selection,
        )

    logger.info(
        f"{catalog_key.upper()} loaded: {sources.n_sources:,} sources "
        f"(flux >= {flux_limit} Jy)"
    )

    sky = create_from_arrays(
        ra_rad=sources.ra_rad,
        dec_rad=sources.dec_rad,
        flux=sources.flux_jy,
        spectral_index=sources.spectral_index,
        ref_freq=np.full(sources.n_sources, info.freq_mhz * 1e6, dtype=np.float64),
        major_arcsec=sources.major_arcsec,
        minor_arcsec=sources.minor_arcsec,
        pa_deg=sources.pa_deg,
        source_name=sources.source_name,
        source_id=sources.source_id,
        model_name=catalog_key,
        reference_frequency=info.freq_mhz * 1e6,
        brightness_conversion=brightness_conversion,
        precision=precision,
    )
    provenance = _build_point_catalog_provenance(
        info=info,
        flux_limit_jy=flux_limit,
        flux_jy=sources.flux_jy,
        catalog_key=catalog_key,
        region=region,
        row_selection=resolved_selection,
    )
    return sky.replace(provenance=provenance)


# =========================================================================
# Public loader functions (registered)
# =========================================================================
