"""Core VizieR loader: column extractors + the parametric loader function.

``_load_from_vizier_catalog`` is the heavy-lifting routine that every
public ``load_<catalog>`` wrapper delegates to. Catalog-specific
behaviour lives in this function's branches keyed off
``info = VIZIER_POINT_CATALOGS[catalog_key]``.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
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
from ...registry import (
    VIZIER_POINT_CATALOGS,
    VizierCatalogEntry,
    VizierRepeatDetections,
    VizierRowRule,
    VizierSurveyParts,
    j2000_name_position_deg,
)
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


def _float64_exact(data: np.ndarray) -> npt.NDArray[np.bool_]:
    """Which values of an integer array float64 holds exactly.

    Every integer of magnitude up to 2**53 is a float64; beyond that only some
    are, so a 64-bit integer column can hold values the conversion would
    round. A value is exact when it converts back to itself. ``info.max + 1``
    is a power of two, so ``float(info.max) + 1.0`` is the first value past
    the type even where ``float(info.max)`` itself rounds up to it.
    """
    values = data.astype(np.float64)
    info = np.iinfo(data.dtype)
    fits = (values >= float(info.min)) & (values < float(info.max) + 1.0)
    exact = fits.copy()
    exact[fits] = values[fits].astype(data.dtype) == data[fits]
    return exact


def _extract_masked_column(
    catalog: _NamedColumns,
    col_name: str,
    *,
    catalog_key: str,
) -> np.ndarray:
    """A numeric table column as a plain float64 ndarray, masked entries -> NaN.

    VizieR serves numbers as floating point or integer columns (WENSS
    ``Sint`` is ``int32``), each of which astroquery parses to a masked
    column whether or not any entry is masked. Every unmasked value is
    converted exactly: floats widen to float64, and an integer must convert
    back to itself (true of every integer of magnitude up to 2**53; a larger
    one float64 cannot hold raises). Text, which a catalog may use for
    decimal numbers, is parsed as such. Masked and non-finite entries become
    NaN. Any other column (a boolean flag, complex or object values) is not
    a number and raises, as does text that is not one; the error names the
    catalog and the column.

    Parameters
    ----------
    catalog : astropy.table.Table
        Source table (from VizieR or TAP query).
    col_name : str
        Column name to extract.
    catalog_key : str
        Catalog named in the error when the column is not numeric.

    Returns
    -------
    np.ndarray
        Plain (non-masked) float64 array with NaN where values were masked or
        non-finite.

    Raises
    ------
    TypeError
        If the column does not hold numbers that float64 represents exactly.
    """
    column = catalog[col_name]
    # np.asarray strips astropy Column/Quantity wrappers (which carry units
    # like deg or mJy) down to a plain ndarray, preventing unit conflicts
    # when the caller multiplies by astropy units (e.g. * u.deg -> deg^2).
    # For a masked column it is the data under the mask, which is never read
    # for a masked entry: it need not be a valid value.
    data = np.asarray(column)
    masked = np.zeros(data.shape, dtype=np.bool_)
    if isinstance(column, np.ma.MaskedArray):
        masked = np.asarray(np.broadcast_to(column.mask, data.shape), dtype=np.bool_)
    present = ~masked
    kind = data.dtype.kind
    if kind == "f":
        values = data.astype(np.float64)
    elif kind in "iu":
        inexact = present & ~_float64_exact(data)
        if np.any(inexact):
            raise TypeError(
                f"Catalog '{catalog_key}': column {col_name!r} is {data.dtype} "
                f"and holds {int(np.count_nonzero(inexact))} integer(s) float64 "
                f"cannot represent exactly (e.g. {data[inexact][0]})."
            )
        values = data.astype(np.float64)
    elif kind in "US":
        values = np.full(data.shape, np.nan, dtype=np.float64)
        try:
            values[present] = data[present].astype(np.float64)
        except ValueError as exc:
            raise TypeError(
                f"Catalog '{catalog_key}': column {col_name!r} holds text that "
                f"is not a number ({exc}). The VizieR schema may have changed."
            ) from exc
    else:
        raise TypeError(
            f"Catalog '{catalog_key}': column {col_name!r} is {data.dtype}, not "
            "a number. The VizieR schema may have changed."
        )
    values[masked] = np.nan
    values[~np.isfinite(values)] = np.nan
    return values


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
    ref_freq_hz: np.ndarray
    source_name: np.ndarray | None
    source_id: np.ndarray | None
    major_arcsec: np.ndarray | None
    minor_arcsec: np.ndarray | None
    pa_deg: np.ndarray | None
    # Image name, preference value and match radius (arcsec) of each row, for
    # catalogs that list a source once per image (the selection's repeat rule);
    # None otherwise.
    image: np.ndarray | None = None
    preference: np.ndarray | None = None
    match_radius_arcsec: np.ndarray | None = None
    # Index into the catalog's ``survey_parts.parts`` of each row's part, for
    # catalogs that join separately observed parts; None otherwise.
    survey_part: np.ndarray | None = None

    @property
    def n_sources(self) -> int:
        return len(self.flux_jy)

    def arrays(self) -> dict[str, np.ndarray | None]:
        """The per-row arrays by field name."""
        return {
            "ra_rad": self.ra_rad,
            "dec_rad": self.dec_rad,
            "flux_jy": self.flux_jy,
            "spectral_index": self.spectral_index,
            "ref_freq_hz": self.ref_freq_hz,
            "source_name": self.source_name,
            "source_id": self.source_id,
            "major_arcsec": self.major_arcsec,
            "minor_arcsec": self.minor_arcsec,
            "pa_deg": self.pa_deg,
            "image": self.image,
            "preference": self.preference,
            "match_radius_arcsec": self.match_radius_arcsec,
            "survey_part": self.survey_part,
        }


def _sources_from_arrays(arrays: Mapping[str, np.ndarray | None]) -> _VizierSources:
    """Rebuild :class:`_VizierSources` from :meth:`_VizierSources.arrays`."""

    def required(name: str) -> np.ndarray:
        values = arrays[name]
        if values is None:
            raise ValueError(f"per-row array {name!r} is missing")
        return values

    return _VizierSources(
        ra_rad=required("ra_rad"),
        dec_rad=required("dec_rad"),
        flux_jy=required("flux_jy"),
        spectral_index=required("spectral_index"),
        ref_freq_hz=required("ref_freq_hz"),
        source_name=arrays["source_name"],
        source_id=arrays["source_id"],
        major_arcsec=arrays["major_arcsec"],
        minor_arcsec=arrays["minor_arcsec"],
        pa_deg=arrays["pa_deg"],
        image=arrays["image"],
        preference=arrays["preference"],
        match_radius_arcsec=arrays["match_radius_arcsec"],
        survey_part=arrays["survey_part"],
    )


def _empty_vizier_sources() -> _VizierSources:
    empty = np.array([], dtype=np.float64)
    return _VizierSources(
        ra_rad=empty,
        dec_rad=empty,
        flux_jy=empty,
        spectral_index=empty,
        ref_freq_hz=empty,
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
    freq_mhz: float,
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
        freq_mhz=_completeness_freq_mhz(info, _empty_vizier_sources(), freq_mhz),
    )
    return create_empty(
        catalog_key,
        brightness_conversion,
        precision=precision,
        reference_frequency=freq_mhz * 1e6,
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


# The float flux constraint is lowered by this fraction of its magnitude. It
# covers a single-precision column read (2**-24 of the printed value) on the
# loader's side, again on the server's, and in the server's reading of the
# token, and the few-ulp gap between the value VizieR prints for a column
# with ``precision="E18"`` (MALS DR2) and the value it compares, in either
# direction (measured on the IDIA and CfA mirrors, 2026-11-26).
_FLUX_CONSTRAINT_MARGIN = Fraction(1, 2**21)
# Decimal places of a float flux constraint, rounded down.
_FLUX_CONSTRAINT_DECIMALS = 9
# Largest flux constraint sent, in the catalog's flux unit: a larger cut is
# sent as this one (no row of a radio catalogue comes near it) and a cut below
# its negative is not sent at all, so every token is a short plain number.
_FLUX_CONSTRAINT_MAX = 10**15


def _vizier_flux_constraint(flux_limit: float, info: VizierCatalogEntry) -> str | None:
    """The VizieR constraint on ``info.flux_col`` for ``flux_limit`` (Jy), or
    ``None`` to send none.

    A row is loaded exactly when its loaded flux, ``value * factor`` in float64
    with ``factor = info.flux_unit_conversion_factor``, is at or above
    ``flux_limit`` (the local cut in :func:`_extract_vizier_sources`). The
    constraint never excludes such a row, and is a plain decimal number
    without exponent, which VizieR accepts on every number column:

    - an integer column (``info.flux_col_integer``) gets the least integer
      ``n`` with ``float(n) * factor >= flux_limit``, so the server selects
      exactly the rows the local cut keeps (VizieR rejects a fraction there);
    - a float column gets the exact quotient ``flux_limit / factor`` (of the
      two doubles), lowered by :data:`_FLUX_CONSTRAINT_MARGIN` of its
      magnitude and rounded down to :data:`_FLUX_CONSTRAINT_DECIMALS` decimal
      places, so the server may return a few rows a hair below the limit,
      which the local cut drops.

    A cut above :data:`_FLUX_CONSTRAINT_MAX` (in the catalog's unit) is sent as
    that bound; a cut below its negative is not sent.
    """
    factor = info.flux_unit_conversion_factor
    quotient = Fraction(flux_limit) / Fraction(factor)
    if quotient > _FLUX_CONSTRAINT_MAX:
        return f">={_FLUX_CONSTRAINT_MAX}"
    if quotient < -_FLUX_CONSTRAINT_MAX:
        return None
    if info.flux_col_integer:
        # float(n) * factor never decreases as n grows, and |n| <= 10**15 is a
        # float64 exactly. ceil(quotient) passes, and below floor(quotient)
        # the product falls short by at least ``factor``, more than half an
        # ulp of ``flux_limit``: the least passing integer is one of the two.
        lowest = math.floor(quotient)
        if float(lowest) * factor < flux_limit:
            lowest += 1
        return f">={lowest}"
    lowered = quotient - abs(quotient) * _FLUX_CONSTRAINT_MARGIN
    scale = 10**_FLUX_CONSTRAINT_DECIMALS
    units = math.floor(lowered * scale)
    whole, fraction = divmod(abs(units), scale)
    digits = f"{fraction:0{_FLUX_CONSTRAINT_DECIMALS}d}".rstrip("0")
    sign = "-" if units < 0 else ""
    return f">={sign}{whole}" + (f".{digits}" if digits else "")


def _fetch_vizier_catalog(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    flux_limit: float,
    region: SkyRegion | None,
    max_rows: int | None,
    allow_full_catalog: bool,
    row_rules: tuple[VizierRowRule, ...],
    repeats: VizierRepeatDetections | None,
) -> Table | None:
    """Fetch the rows VizieR selects from ``info.vizier_table``, or ``None``.

    ``repeats`` is the selection's repeat rule
    (:meth:`VizierCatalogEntry.resolve_repeat_detections`); its columns are
    requested too.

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
        if info.freq_col:
            needed_cols.append(info.freq_col)
        if info.survey_parts is not None:
            needed_cols.append(info.survey_parts.column)
        if repeats is not None:
            needed_cols.extend([repeats.image_col, repeats.preferred_min_col])
            if repeats.extended_col is not None and repeats.size_col is not None:
                needed_cols.extend([repeats.extended_col, repeats.size_col])
        needed_cols.extend(rule.column for rule in row_rules)
        # A rule may constrain a column read for another purpose (MALS DR2's
        # DistPtg is the repeat preference and the 1.1 deg cut): ask once.
        needed_cols = list(dict.fromkeys(needed_cols))
        v: _VizierQueries = Vizier(columns=needed_cols, row_limit=max_rows or -1)

        # The row rules go to the server with the flux cut, so ``row_limit``
        # (``max_rows``) counts rows that pass every rule and the server's
        # flux cut, which may keep a few rows just below the limit (see
        # :func:`_vizier_flux_constraint`). It also counts rows the loader
        # drops afterwards (such a row, a repeat detection, or a survey part's
        # row whose source another part supplies), which are not replaced.
        flux_constraint = _vizier_flux_constraint(flux_limit, info)
        v.column_filters = {
            **({} if flux_constraint is None else {info.flux_col: flux_constraint}),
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
    rows: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    """Which of *catalog*'s ``rows`` satisfy every row rule (masked values fail).

    Only ``rows`` (the rows at or above the flux limit) are judged; every
    other row is ``False``. A row below the limit is dropped by the flux cut
    whatever it holds: the server's flux cut, never stricter than the loader's,
    may return it (:func:`_vizier_flux_constraint`), so it neither proves nor
    disproves that the server applied the rules.

    Text values are compared as text whether VizieR's parser returns them as
    ``str`` or as ``bytes``. Rows that fail a rule mean the server did not
    apply a constraint it was sent; they are dropped with a warning. An
    answer whose judged rows *all* fail raises: it cannot show that the
    selection is empty, and it is what a renamed value or changed column type
    looks like, which must not turn every load into an empty sky.
    """
    keep = rows.copy()
    for rule in row_rules:
        try:
            column = catalog[rule.column]
        except KeyError as exc:
            raise RuntimeError(
                f"Catalog '{catalog_key}': VizieR returned no {rule.column!r} "
                f"column, which the row rule '{rule.description}' needs. "
                "The VizieR schema may have changed."
            ) from exc
        # A masked value cannot show that its row passes. Integer flags and
        # text cannot take the NaN fill other columns use, so the mask of an
        # astropy MaskedColumn (a numpy MaskedArray) is read here.
        values = np.asarray(column)
        if values.dtype.kind == "S":
            values = values.astype(str)
        if rule.max_value is not None:
            if values.dtype.kind not in "iuf":
                raise RuntimeError(
                    f"Catalog '{catalog_key}': VizieR returned {rule.column!r} as "
                    f"{values.dtype}, not a number, which the row rule "
                    f"'{rule.description}' needs. The VizieR schema may have changed."
                )
            numbers = values.astype(np.float64)
            passes = np.isfinite(numbers) & (numbers <= rule.max_value)
        elif rule.exclude_value is not None:
            if values.dtype.kind != "U":
                raise RuntimeError(
                    f"Catalog '{catalog_key}': VizieR returned {rule.column!r} as "
                    f"{values.dtype}, not text, which the row rule "
                    f"'{rule.description}' needs. The VizieR schema may have changed."
                )
            # An exclusion rule keeps every value but one, so a blank, masked
            # or undocumented value would pass unseen: it raises instead.
            unknown = ~np.isin(values, rule.allowed_values)
            if isinstance(column, np.ma.MaskedArray):
                unknown |= np.broadcast_to(
                    np.asarray(column.mask, dtype=np.bool_), unknown.shape
                )
            unknown &= rows
            if np.any(unknown):
                examples = sorted({repr(str(v)) for v in values[unknown]})[:5]
                raise RuntimeError(
                    f"Catalog '{catalog_key}': VizieR returned "
                    f"{int(np.count_nonzero(unknown)):,} row(s) whose "
                    f"{rule.column!r} is blank, masked or not one of the "
                    f"catalogue's values {list(rule.allowed_values)} (e.g. "
                    f"{', '.join(examples)}), so the row rule "
                    f"'{rule.description}' cannot tell what they are. The "
                    "catalogue may have changed."
                )
            passes = values != rule.exclude_value
        else:
            passes = np.isin(values, rule.keep_values)
        if isinstance(column, np.ma.MaskedArray):
            masked = np.asarray(column.mask, dtype=np.bool_)
            passes &= ~np.broadcast_to(masked, passes.shape)
        keep &= passes
    n_judged = int(np.count_nonzero(rows))
    n_rejected = n_judged - int(np.count_nonzero(keep))
    if n_rejected and n_rejected == n_judged:
        sent = ", ".join(f"{rule.column}{rule.vizier_constraint}" for rule in row_rules)
        raise RuntimeError(
            f"Catalog '{catalog_key}': VizieR returned {n_rejected:,} row(s) at "
            f"or above the flux limit and none satisfies the row rules it was "
            f"sent ({sent}). The server did not apply them, or the column's "
            "values or type changed; an empty sky cannot be concluded from "
            "this answer."
        )
    if n_rejected:
        logger.warning(
            f"{catalog_key.upper()}: VizieR returned {n_rejected:,} row(s) that "
            "fail the catalog's row rules (of its rows at or above the flux "
            "limit); they are dropped here, but max_rows may then have counted "
            "them."
        )
    return keep


# Frequency units a VizieR frequency column is converted from, to Hz.
_FREQUENCY_UNIT_TO_HZ: dict[str, float] = {
    "Hz": 1.0,
    "kHz": 1e3,
    "MHz": 1e6,
    "GHz": 1e9,
}


def _catalog_frequencies_hz(
    catalog: _NamedColumns, col_name: str, *, catalog_key: str
) -> np.ndarray:
    """Each row's frequency from ``col_name``, in Hz, as the catalogue prints it.

    The value is converted from the column's VizieR unit (Hz, kHz, MHz or
    GHz). VizieR declares narrow floats such as ``F7.2`` as single precision,
    which cannot hold a printed value like 1381.01 (it reads back as
    1381.010009765625), so a column that declares a decimal ``precision`` is
    rounded to it, giving the double nearest the printed value. A
    single-precision column that declares no decimal precision cannot be
    recovered and raises, as does a column without a frequency unit. An
    integer column is exact as it stands; a column that does not hold numbers
    raises (:func:`_extract_masked_column`).
    """
    column: object = catalog[col_name]
    unit = str(getattr(column, "unit", None))
    if unit not in _FREQUENCY_UNIT_TO_HZ:
        raise RuntimeError(
            f"Catalog '{catalog_key}': frequency column {col_name!r} has unit "
            f"{unit!r} in the VizieR answer, not one of "
            f"{sorted(_FREQUENCY_UNIT_TO_HZ)}. The VizieR schema may have changed."
        )
    # VizieR's VOTable ``precision`` attribute, kept in the column ``meta``.
    get_meta: object = getattr(getattr(column, "meta", None), "get", None)
    declared: object = get_meta("precision") if callable(get_meta) else None
    # A masked value has no frequency: NaN, which the caller rejects. A column
    # that is not numeric raises; an integer column is exact as it stands.
    values = _extract_masked_column(catalog, col_name, catalog_key=catalog_key)
    data = np.asarray(column)
    if isinstance(declared, str) and declared.isdigit():
        values = np.round(values, int(declared))
    elif data.dtype.kind == "f" and data.dtype.itemsize < 8:
        raise RuntimeError(
            f"Catalog '{catalog_key}': frequency column {col_name!r} is "
            f"{data.dtype} with no decimal precision declared, so its printed "
            "values cannot be recovered exactly."
        )
    return values * _FREQUENCY_UNIT_TO_HZ[unit]


def _survey_part_index(
    catalog: Table,
    parts: VizierSurveyParts,
    rows: npt.NDArray[np.intp],
    *,
    catalog_key: str,
) -> npt.NDArray[np.intp]:
    """Index into ``parts.parts`` of the part of each of ``rows``, read from
    ``parts.column``.

    A row belongs to the part whose prefix starts its value (the registry
    model ensures at most one does). A row whose value starts with no part's
    prefix, or is masked, raises: its frequency would be unknown.
    """
    try:
        values = _extract_text_column(catalog, parts.column)[rows]
    except KeyError as exc:
        raise RuntimeError(
            f"Catalog '{catalog_key}': VizieR returned no {parts.column!r} "
            "column, which names each row's survey part. The VizieR schema may "
            "have changed."
        ) from exc
    index = np.full(len(values), -1, dtype=np.intp)
    for k, part in enumerate(parts.parts):
        index[np.char.startswith(values, part.prefix)] = k
    unknown = index < 0
    if np.any(unknown):
        examples = sorted({str(value) for value in values[unknown]})[:5]
        raise RuntimeError(
            f"Catalog '{catalog_key}': {int(np.count_nonzero(unknown)):,} row(s) "
            f"have a {parts.column!r} value that starts with no survey part's "
            f"prefix ({[part.prefix for part in parts.parts]}), e.g. {examples}, "
            "so their frequency is unknown. The catalogue may have changed."
        )
    return index


def _extract_vizier_sources(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    catalog: Table,
    flux_limit: float,
    freq_mhz: float,
    row_rules: tuple[VizierRowRule, ...],
    repeats: VizierRepeatDetections | None,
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

    served_kind = np.asarray(catalog[info.flux_col]).dtype.kind
    if (served_kind in "iu") != info.flux_col_integer:
        declared = "an integer" if info.flux_col_integer else "a float"
        raise RuntimeError(
            f"Catalog '{catalog_key}': VizieR served {info.flux_col!r} as "
            f"{np.asarray(catalog[info.flux_col]).dtype}, but the registry "
            f"declares {declared} column, whose flux constraint was sent. The "
            "VizieR schema may have changed."
        )
    flux_raw = _extract_masked_column(catalog, info.flux_col, catalog_key=catalog_key)
    # The cut: a row loads exactly when its loaded flux in Jy is at or above
    # the limit. The server's cut is never stricter (:func:`_vizier_flux_constraint`)
    # and may return rows just below it, which are dropped here.
    flux_jy_raw = flux_raw * info.flux_unit_conversion_factor
    flux_valid = np.isfinite(flux_jy_raw) & (flux_jy_raw >= flux_limit)
    if row_rules:
        flux_valid &= _row_rule_mask(
            catalog_key=catalog_key,
            catalog=catalog,
            row_rules=row_rules,
            rows=flux_valid,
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
        ra_raw = _extract_masked_column(catalog, info.ra_col, catalog_key=catalog_key)
        dec_raw = _extract_masked_column(catalog, info.dec_col, catalog_key=catalog_key)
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
        spindex_raw = _extract_masked_column(
            catalog, info.spindex_col, catalog_key=catalog_key
        )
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
        raw_maj = _extract_masked_column(
            catalog, info.major_col, catalog_key=catalog_key
        )[valid_indices]
        raw_min = _extract_masked_column(
            catalog, info.minor_col, catalog_key=catalog_key
        )[valid_indices]
        raw_pa = _extract_masked_column(catalog, info.pa_col, catalog_key=catalog_key)[
            valid_indices
        ]
        gauss_major = np.where(np.isfinite(raw_maj), raw_maj, 0.0)
        gauss_minor = np.where(np.isfinite(raw_min), raw_min, 0.0)
        gauss_pa = np.where(np.isfinite(raw_pa), raw_pa, 0.0)

    survey_part = None
    if info.survey_parts is not None:
        survey_part = _survey_part_index(
            catalog, info.survey_parts, valid_indices, catalog_key=catalog_key
        )
        part_hz = np.array(
            [part.freq_mhz * 1e6 for part in info.survey_parts.parts],
            dtype=np.float64,
        )
        ref_freq_hz = part_hz[survey_part]
    elif info.freq_col is None:
        ref_freq_hz = np.full(n, freq_mhz * 1e6, dtype=np.float64)
    else:
        ref_freq_hz = _catalog_frequencies_hz(
            catalog, info.freq_col, catalog_key=catalog_key
        )[valid_indices]
        if not np.all(np.isfinite(ref_freq_hz) & (ref_freq_hz > 0.0)):
            raise RuntimeError(
                f"Catalog '{catalog_key}': {int(np.sum(~(ref_freq_hz > 0.0)))} "
                f"loaded row(s) have no positive {info.freq_col!r} frequency, "
                "so their flux cannot be placed in frequency."
            )

    image = None
    preference = None
    match_radius = None
    if repeats is not None:
        image = _extract_text_column(catalog, repeats.image_col)[valid_indices]
        preference = _extract_masked_column(
            catalog, repeats.preferred_min_col, catalog_key=catalog_key
        )[valid_indices]
        if np.any(image == "") or not np.all(np.isfinite(preference)):
            raise RuntimeError(
                f"Catalog '{catalog_key}': a loaded row has no "
                f"{repeats.image_col!r} or no {repeats.preferred_min_col!r} "
                "value, so its repeat detections cannot be resolved."
            )
        match_radius = np.full(n, repeats.radius_arcsec, dtype=np.float64)
        if (
            repeats.extended_col is not None
            and repeats.size_col is not None
            and repeats.size_fraction is not None
        ):
            extended = np.isin(
                _extract_text_column(catalog, repeats.extended_col)[valid_indices],
                repeats.extended_values,
            )
            size = _extract_masked_column(
                catalog, repeats.size_col, catalog_key=catalog_key
            )[valid_indices]
            if np.any(extended & ~np.isfinite(size)):
                raise RuntimeError(
                    f"Catalog '{catalog_key}': an extended row has no "
                    f"{repeats.size_col!r} value, so its match radius is unknown."
                )
            scaled = np.where(extended, repeats.size_fraction * size, 0.0)
            match_radius = np.maximum(match_radius, scaled)

    return _VizierSources(
        ra_rad=sc.ra.rad,
        dec_rad=sc.dec.rad,
        flux_jy=flux_jy,
        spectral_index=alpha_arr,
        ref_freq_hz=ref_freq_hz,
        source_name=source_name,
        source_id=source_id,
        major_arcsec=gauss_major,
        minor_arcsec=gauss_minor,
        pa_deg=gauss_pa,
        image=image,
        preference=preference,
        match_radius_arcsec=match_radius,
        survey_part=survey_part,
    )


def _apply_region_and_dedup(
    *,
    sources: _VizierSources,
    region: SkyRegion | None,
) -> _VizierSources:
    if region is None or sources.n_sources == 0:
        return sources

    filtered = apply_point_region_filter(sources.arrays(), region)
    if len(region._iter_atomic()) > 1:
        filtered = deduplicate_union_point_sources(filtered)

    return _sources_from_arrays(filtered)


def _superseded_row_keys(
    sources: _VizierSources, info: VizierCatalogEntry
) -> npt.NDArray[np.int64]:
    """``(RA, Dec, flux)`` key of each row, in the units of
    :attr:`VizierSurveyPart.superseded_rows`: RA in 0.01 s of time and Dec in
    0.1 arcsec (the precision VizieR prints them with, recovered from the
    parsed positions) and the flux as an integer in the catalog's flux unit."""
    ra_cs = np.rint(np.rad2deg(sources.ra_rad) * (360_000.0 / 15.0))
    dec_ds = np.rint(np.rad2deg(sources.dec_rad) * 36_000.0)
    flux = np.rint(sources.flux_jy / info.flux_unit_conversion_factor)
    return np.stack([ra_cs, dec_ds, flux], axis=1).astype(np.int64)


def _drop_superseded_rows(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    parts: VizierSurveyParts,
    sources: _VizierSources,
) -> _VizierSources:
    """Drop the rows of a survey part whose sources another part supplies.

    A row is dropped when its part lists it in ``superseded_rows``. The list
    is packaged with the registry, so whether a row loads does not depend on
    the region requested or on which other rows a query returns.
    """
    part = sources.survey_part
    if part is None or sources.n_sources == 0:
        return sources
    keys = _superseded_row_keys(sources, info)
    drop = np.zeros(sources.n_sources, dtype=np.bool_)
    for k, spec in enumerate(parts.parts):
        mine = np.flatnonzero(part == k)
        if not spec.superseded_rows or not len(mine):
            continue
        listed = {tuple(row) for row in spec.superseded_rows}
        drop[mine] = [tuple(int(v) for v in keys[i]) in listed for i in mine]
    n_dropped = int(np.count_nonzero(drop))
    if n_dropped == 0:
        return sources
    logger.info(
        f"{catalog_key.upper()}: {n_dropped:,} row(s) not loaded whose source "
        "another survey part lists and supplies."
    )
    kept = {
        name: None if values is None else values[~drop]
        for name, values in sources.arrays().items()
    }
    return _sources_from_arrays(kept)


def _completeness_freq_mhz(
    info: VizierCatalogEntry, sources: _VizierSources, freq_mhz: float
) -> float:
    """Frequency (MHz) of the flux-completeness band of a load.

    ``freq_mhz`` for a catalog of one survey. For a catalog of several parts,
    whose flux limit applies to each row's flux at its own part's frequency,
    the highest frequency of the parts the loaded rows come from (of every
    part for an empty load): a source whose flux falls with frequency, at or
    above the limit there, is at or above it at its own part's frequency too.
    """
    parts = info.survey_parts
    if parts is None:
        return freq_mhz
    loaded = (
        np.unique(sources.survey_part)
        if sources.survey_part is not None and sources.n_sources > 0
        else np.arange(len(parts.parts))
    )
    return max(parts.parts[int(k)].freq_mhz for k in loaded)


# Rows whose candidate pairs are tested at once in :func:`_pairs_within`;
# bounds its memory on a full-catalogue load.
_PAIR_CHUNK_ROWS = 20_000


def _pairs_within(
    ra_rad: np.ndarray, dec_rad: np.ndarray, radius_rad: np.ndarray
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Pairs of rows ``(i, j)``, ``i != j``, at most ``radius_rad[i]`` apart.

    Each row is the centre of its own search: rows are swept in declination
    (two rows within a radius differ in declination by at most that radius)
    and each candidate is tested on the exact great-circle chord between the
    unit vectors. A pair within both rows' radii is returned in both orders.
    """
    n = len(ra_rad)
    cos_dec = np.cos(dec_rad)
    xyz = np.stack(
        [cos_dec * np.cos(ra_rad), cos_dec * np.sin(ra_rad), np.sin(dec_rad)], axis=1
    )
    order = np.argsort(dec_rad, kind="stable")
    dec_sorted = dec_rad[order]
    lower = np.searchsorted(dec_sorted, dec_rad - radius_rad, side="left")
    upper = np.searchsorted(dec_sorted, dec_rad + radius_rad, side="right")
    found_first: list[npt.NDArray[np.intp]] = []
    found_second: list[npt.NDArray[np.intp]] = []
    for start in range(0, n, _PAIR_CHUNK_ROWS):
        rows = np.arange(start, min(start + _PAIR_CHUNK_ROWS, n))
        counts = upper[rows] - lower[rows]
        first = np.repeat(rows, counts)
        offsets = np.arange(int(counts.sum())) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        second = order[np.repeat(lower[rows], counts) + offsets]
        chord = np.linalg.norm(xyz[first] - xyz[second], axis=1)
        within = (chord <= 2.0 * np.sin(radius_rad[first] / 2.0)) & (first != second)
        found_first.append(first[within].astype(np.intp))
        found_second.append(second[within].astype(np.intp))
    if not found_first:
        empty = np.zeros(0, dtype=np.intp)
        return empty, empty
    return np.concatenate(found_first), np.concatenate(found_second)


def _repeat_groups(
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    image: np.ndarray,
    radius_arcsec: np.ndarray,
) -> npt.NDArray[np.intp]:
    """Group label of each row: rows of different images within the larger of
    their two match radii, linked directly or through other rows, share a
    label (the smallest row index of their group)."""
    n = len(ra_rad)
    first, second = _pairs_within(
        ra_rad, dec_rad, radius_arcsec * (np.pi / (180.0 * 3600.0))
    )
    linked = image[first] != image[second]
    first, second = first[linked], second[linked]
    labels = np.arange(n, dtype=np.intp)
    while True:
        lowest = np.minimum(labels[first], labels[second])
        updated = labels.copy()
        np.minimum.at(updated, first, lowest)
        np.minimum.at(updated, second, lowest)
        updated = updated[updated]
        if np.array_equal(updated, labels):
            return labels
        labels = updated


# Rows whose distances to every image centre are computed at once in
# :func:`_covered_by_nearer_image`; bounds its memory on a full-catalogue load.
_COVERAGE_CHUNK_ROWS = 20_000


def _unit_vectors(ra_rad: np.ndarray, dec_rad: np.ndarray) -> npt.NDArray[np.float64]:
    cos_dec = np.cos(dec_rad)
    return np.stack(
        [cos_dec * np.cos(ra_rad), cos_dec * np.sin(ra_rad), np.sin(dec_rad)], axis=1
    )


def _covered_by_nearer_image(
    *,
    catalog_key: str,
    ra_rad: np.ndarray,
    dec_rad: np.ndarray,
    image: np.ndarray,
    group: npt.NDArray[np.intp],
    repeats: VizierRepeatDetections,
) -> npt.NDArray[np.bool_]:
    """Rows that another image covers with its centre nearer to them.

    A row is marked when an image other than its own covers its position and
    that image's centre is nearer to the row than its own image's centre,
    unless that image has a row in the row's group, and, with
    ``repeats.image_noise``, unless that image's noise exceeds
    ``repeats.claim_noise_ratio`` times the noise of the row's own image. An
    image covers its footprint about its centre in the SIN projection, axes
    along RA (east) and Dec (north), on the near hemisphere: the square of
    half side ``repeats.image_half_side_arcsec`` or the ellipse of semi-axes
    ``repeats.image_semi_axes_arcsec``. Every image is named by its
    ``JHHMMSS.ss+DDMMSS.s`` centre in ``repeats.image_centres``; a row of an
    image not listed there raises.
    """
    image_centres = repeats.image_centres
    index = {name: k for k, name in enumerate(image_centres)}
    names = [str(name) for name in image]
    unknown = sorted(set(names) - set(index))
    if unknown:
        raise RuntimeError(
            f"Catalog '{catalog_key}': rows name image(s) {unknown[:5]} that are "
            "not among the catalog's image centres, so the images covering them "
            "are unknown. The catalogue may have changed."
        )
    own = np.array([index[name] for name in names], dtype=np.intp)
    centres = np.deg2rad(np.array([j2000_name_position_deg(n) for n in image_centres]))
    centre_ra, centre_dec = centres[:, 0], centres[:, 1]
    centre_xyz = _unit_vectors(centre_ra, centre_dec)
    row_xyz = _unit_vectors(ra_rad, dec_rad)
    semi_axes_rad: tuple[float, float] | None = None
    half_side_rad = 0.0
    if repeats.image_semi_axes_arcsec is not None:
        east_arcsec, north_arcsec = repeats.image_semi_axes_arcsec
        semi_axes_rad = (
            float(np.deg2rad(east_arcsec / 3600.0)),
            float(np.deg2rad(north_arcsec / 3600.0)),
        )
    elif repeats.image_half_side_arcsec is not None:
        half_side_rad = float(np.deg2rad(repeats.image_half_side_arcsec / 3600.0))
    else:
        raise ValueError(
            f"Catalog '{catalog_key}': image centres without a footprint, which "
            "the registry model rejects."
        )
    noise = np.asarray(repeats.image_noise, dtype=np.float64)
    n_images = len(image_centres)
    in_group = np.unique(group * n_images + own)
    marked = np.zeros(len(names), dtype=np.bool_)
    for start in range(0, len(names), _COVERAGE_CHUNK_ROWS):
        rows = np.arange(start, min(start + _COVERAGE_CHUNK_ROWS, len(names)))
        cosines = row_xyz[rows] @ centre_xyz.T
        own_cosine = cosines[np.arange(len(rows)), own[rows]]
        local, other = np.nonzero(cosines > own_cosine[:, None])
        row = rows[local]
        delta_ra = ra_rad[row] - centre_ra[other]
        l_coord = np.cos(dec_rad[row]) * np.sin(delta_ra)
        m_coord = np.sin(dec_rad[row]) * np.cos(centre_dec[other]) - np.cos(
            dec_rad[row]
        ) * np.sin(centre_dec[other]) * np.cos(delta_ra)
        covers = cosines[local, other] > 0.0
        if semi_axes_rad is not None:
            east_rad, north_rad = semi_axes_rad
            covers &= (l_coord / east_rad) ** 2 + (m_coord / north_rad) ** 2 <= 1.0
        else:
            covers &= (np.abs(l_coord) <= half_side_rad) & (
                np.abs(m_coord) <= half_side_rad
            )
        claims = covers & ~np.isin(group[row] * n_images + other, in_group)
        if repeats.claim_noise_ratio is not None:
            claims &= noise[other] <= repeats.claim_noise_ratio * noise[own[row]]
        marked[row[claims]] = True
    return marked


def _keep_one_detection(
    *,
    catalog_key: str,
    repeats: VizierRepeatDetections | None,
    sources: _VizierSources,
) -> _VizierSources:
    """Apply ``repeats`` (the selection's repeat rule): keep one image of each
    repeat group.

    Each group of repeat detections (:func:`_repeat_groups`) keeps only its
    rows from the image of the row with the smallest preference value; on a
    tie, the image whose name sorts first, so the choice does not depend on
    the order VizieR returns rows in. A row with no repeat is its own group
    and is kept. With image centres, a kept row is then dropped when a nearer
    image covers it (:func:`_covered_by_nearer_image`).
    """
    image = sources.image
    preference = sources.preference
    radius = sources.match_radius_arcsec
    if repeats is None or image is None or preference is None or radius is None:
        return sources
    labels = _repeat_groups(sources.ra_rad, sources.dec_rad, image, radius)
    _, group = np.unique(labels, return_inverse=True)
    order = np.lexsort((image, preference, group))
    starts = np.ones(len(order), dtype=np.bool_)
    starts[1:] = group[order][1:] != group[order][:-1]
    kept_image = image[order[starts]]
    keep = image == kept_image[group]
    n_dropped = int(np.count_nonzero(~keep))
    n_covered = 0
    if repeats.image_centres:
        covered = keep & _covered_by_nearer_image(
            catalog_key=catalog_key,
            ra_rad=sources.ra_rad,
            dec_rad=sources.dec_rad,
            image=image,
            group=group.astype(np.intp),
            repeats=repeats,
        )
        n_covered = int(np.count_nonzero(covered))
        keep &= ~covered
    if n_dropped == 0 and n_covered == 0:
        return sources
    if n_dropped:
        n_groups = int(np.count_nonzero(np.bincount(group) > 1))
        logger.info(
            f"{catalog_key.upper()}: {n_dropped:,} repeat detection(s) of "
            f"{n_groups:,} source(s) seen in more than one {repeats.image_col!r} "
            f"dropped; each keeps the {repeats.image_col!r} of its detection with "
            f"the smallest {repeats.preferred_min_col!r}."
        )
    if n_covered:
        logger.info(
            f"{catalog_key.upper()}: {n_covered:,} row(s) dropped where a "
            f"{repeats.image_col!r} with a nearer centre covers them."
        )
    kept = {
        name: None if values is None else values[keep]
        for name, values in sources.arrays().items()
    }
    return _sources_from_arrays(kept)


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
        Flux cut in Jy: a row loads exactly when its loaded flux (the
        catalogued value times the unit factor, in float64) is at or above
        it, so a row at the limit loads. Any finite number: 0 keeps every
        row with a non-negative flux, a positive limit below the catalogue's
        resolution every row with a positive one, and a negative limit also
        the catalogue's negative fluxes down to it. The server is sent a cut
        that is never stricter (an integer for an integer flux column); a
        non-finite limit raises.
    brightness_conversion : str, default="rayleigh-jeans"
        Conversion method: "planck" or "rayleigh-jeans".
    region : SkyRegion, optional
        If given, only sources inside this sky region are loaded.
        Uses VizieR ``query_region()`` for server-side spatial
        filtering, then applies a client-side trim via
        :func:`~radiosim.core.sky.support.region_filter.apply_point_region_filter`
        (and union deduplication when the region is a multi-cone union).
    max_rows : int, optional
        Maximum number of rows VizieR returns per query. The server's flux
        cut and the catalog's row rules are applied by the server first, so
        it counts rows that pass them. The server's flux cut is never stricter
        than ``flux_limit`` but may be looser: on a float column it is lowered
        by a part in 2**21 of the limit, and VizieR rounds a cut on a column
        it prints to a fixed number of decimals to those decimals, so rows up
        to half a printed unit below the limit can be returned and counted.
        Rows the loader drops after the query are counted but not replaced,
        so a load can hold fewer rows: such rows below the limit, repeat
        detections of another image (``repeat_detections``, MALS) and the rows
        of a survey part whose source another part supplies (``survey_parts``,
        WENSS).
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
        If ``catalog_key`` is not in ``VIZIER_POINT_CATALOGS`` or
        ``flux_limit`` is not finite.
    """
    if catalog_key not in VIZIER_POINT_CATALOGS:
        raise ValueError(
            f"Unknown VizieR catalog key '{catalog_key}'. "
            f"Available: {sorted(VIZIER_POINT_CATALOGS.keys())}"
        )

    if not math.isfinite(flux_limit):
        raise ValueError(
            f"flux_limit must be a finite number of Jy, got {flux_limit!r}."
        )
    info = VIZIER_POINT_CATALOGS[catalog_key]
    row_rules = info.resolve_row_rules(row_selection)
    resolved_selection = (
        (row_selection or info.default_row_selection) if info.row_selections else None
    )
    # The flux limit, the model reference frequency and the provenance band
    # are at the selected rows' nominal frequency; each row's ``ref_freq``
    # comes from ``info.freq_col`` when the catalog has one.
    freq_mhz = info.resolve_freq_mhz(row_selection)
    repeats = info.resolve_repeat_detections(row_selection)
    catalog = _fetch_vizier_catalog(
        catalog_key=catalog_key,
        info=info,
        flux_limit=flux_limit,
        region=region,
        max_rows=max_rows,
        allow_full_catalog=allow_full_catalog,
        row_rules=row_rules,
        repeats=repeats,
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
            freq_mhz=freq_mhz,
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
        freq_mhz=freq_mhz,
        row_rules=row_rules,
        repeats=repeats,
    )
    sources = _apply_region_and_dedup(sources=sources, region=region)
    n_in_region = sources.n_sources
    if info.survey_parts is not None and info.resolve_splits_part_overlap(
        row_selection
    ):
        sources = _drop_superseded_rows(
            catalog_key=catalog_key,
            info=info,
            parts=info.survey_parts,
            sources=sources,
        )
    n_passed = sources.n_sources
    sources = _keep_one_detection(
        catalog_key=catalog_key, repeats=repeats, sources=sources
    )

    if sources.n_sources == 0:
        if n_in_region == 0:
            reason = "no fetched row passed the flux limit, row rules and region"
        elif n_passed == 0:
            reason = (
                f"each of the {n_in_region:,} fetched row(s) that passed the "
                "flux limit, row rules and region is a row of one survey part "
                "whose source another part lists and supplies"
            )
        elif repeats is None:
            reason = "no fetched row passed the flux limit, row rules and region"
        else:
            reason = (
                f"each of the {n_passed:,} fetched row(s) that passed the flux "
                "limit, row rules and region was dropped as a repeat of a "
                f"detection kept from another {repeats.image_col!r} or as sky "
                f"that a {repeats.image_col!r} with a nearer centre covers"
            )
        _warn_empty_load(
            catalog_key=catalog_key,
            region=region,
            flux_limit=flux_limit,
            row_selection=resolved_selection,
            reason=reason,
        )
        return _empty_vizier_sky(
            info=info,
            catalog_key=catalog_key,
            flux_limit=flux_limit,
            freq_mhz=freq_mhz,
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
        ref_freq=sources.ref_freq_hz,
        major_arcsec=sources.major_arcsec,
        minor_arcsec=sources.minor_arcsec,
        pa_deg=sources.pa_deg,
        source_name=sources.source_name,
        source_id=sources.source_id,
        model_name=catalog_key,
        reference_frequency=freq_mhz * 1e6,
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
        freq_mhz=_completeness_freq_mhz(info, sources, freq_mhz),
    )
    return sky.replace(provenance=provenance)


# =========================================================================
# Public loader functions (registered)
# =========================================================================
