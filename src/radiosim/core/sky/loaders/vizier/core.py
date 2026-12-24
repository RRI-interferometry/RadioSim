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
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from importlib import import_module
from io import BytesIO
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, overload
from xml.etree import ElementTree

import numpy as np
import numpy.typing as npt
from astroquery.vizier import VizierClass
from typing_extensions import override

from radiosim.utils.network import (
    HTTPStatusError,
    http_error_status,
    http_status_text,
    require_service,
)
from radiosim.utils.vizier_host import validate_vizier_host

from ...operations.factories import create_empty, create_from_arrays
from ...operations.region import SkyRegion
from ...registry import (
    VIZIER_POINT_CATALOGS,
    CatalogFluxColumn,
    CatalogPolarization,
    DuplicatePartnerRule,
    OuterFluxReport,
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
from ...support.server_region import enclosing_cone
from .conventions import flux_limit_message, pointing_option_messages
from .polarization import (
    load_linear_polarization,
    polarization_report,
    resolve_linear_polarization,
)
from .provenance import _build_point_catalog_provenance
from .sizes import SizeRule, finish_sizes, load_sizes, resolve_size_rule
from .spectral import IndexRule, assign_indices, index_report, resolve_index_rule

if TYPE_CHECKING:
    from astropy.coordinates import SkyCoord as SkyCoordinate
    from astropy.units import Quantity

    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky.containers.model import SkyModel

logger = logging.getLogger(__name__)

# astropy ships no type stubs: what this module takes from it enters as
# ``Any`` here, and an astropy ``Table`` is annotated as ``Table``.
_astropy_units: Any = import_module("astropy.units")
_astropy_coordinates: Any = import_module("astropy.coordinates")
Angle: Any = _astropy_coordinates.Angle
SkyCoord: Any = _astropy_coordinates.SkyCoord
Table: TypeAlias = Any

# Units by name: ``u.deg`` is generated at run time, ``u.Unit("deg")`` is the
# same object.
_DEGREE = _astropy_units.Unit("deg")
_HOURANGLE = _astropy_units.Unit("hourangle")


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


# VizieR's VOTable ``precision`` of a number column: a count of decimals
# (``2``, ``F2``) or, after ``E``, of decimals of the mantissa (VizieR prints an
# ``E18`` column as 2.644966944599999592e-01).
_DECLARED_PRECISION = re.compile(r"(?P<form>[EF]?)(?P<digits>\d{1,2})")


def _declared_precision(column: object) -> tuple[str, int] | None:
    """``(form, digits)`` of a column's VOTable ``precision``, or ``None``.

    astropy keeps the attribute in the column's ``meta``. ``form`` is ``"F"``
    (``digits`` decimals) or ``"E"`` (``digits`` decimals of the mantissa).
    """
    declared = _meta(column).get("precision")
    match = (
        _DECLARED_PRECISION.fullmatch(declared) if isinstance(declared, str) else None
    )
    if match is None:
        return None
    return match["form"] or "F", int(match["digits"])


def _scaled(values: npt.NDArray[np.float64], exponent: int) -> npt.NDArray[np.float64]:
    """``values * 10**exponent``, each rounded once: the power of ten is an
    exact double (up to 10**22) and is multiplied or divided by."""
    return values / 10.0**-exponent if exponent < 0 else values * 10.0**exponent


def _printed_fixed(
    data: np.ndarray, decimals: int, exponent: int
) -> npt.NDArray[np.float64] | None:
    """The doubles nearest ``printed * 10**exponent``, where ``printed`` is each
    value's own decimal number of ``decimals`` decimals, or ``None`` when some
    value is not (or not only) the nearest of one such number.

    The number is ``n / 10**decimals`` for an integer ``n``. Two such numbers
    share a nearest value only if it is spaced more widely than they are; where
    it is not, ``n`` is below 2**53, an exact double, and the checked ``n`` is
    the one printed.
    """
    values = data.astype(np.float64)
    integers = np.rint(values * 10.0**decimals)
    back = (integers / 10.0**decimals).astype(data.dtype)
    spacing = np.spacing(np.abs(data)).astype(np.float64)
    identified = (back == data) & (spacing < 10.0**-decimals)
    if np.all(identified):
        return _scaled(integers, exponent - decimals)
    if data.dtype.itemsize < 8:
        return None
    # A double printed with more digits than it holds (MALS DR2 ``FluxP``,
    # ``F24.18``: ``15.378602823979997893``) is no number of ``decimals``
    # decimals the spacing test can name, yet the text is the double's own
    # value rounded to ``decimals`` places, so it is rebuilt exactly from the
    # double, which the text identifies: printing the double again gives the
    # text, and the text parses back to the double (checked, else None).
    out = _scaled(integers, exponent - decimals)
    for k in np.flatnonzero(~identified):
        text = f"{float(values[k]):.{decimals}f}"
        if float(text) != float(values[k]):
            return None
        out[k] = float(Decimal(text).scaleb(exponent))
    return out


def _printed_scientific(
    data: np.ndarray, decimals: int, exponent: int
) -> npt.NDArray[np.float64] | None:
    """As :func:`_printed_fixed` for a number printed with ``decimals`` decimals
    of its mantissa (``-8.4743e-01``)."""
    printed = [f"{float(value):.{decimals}e}".split("e") for value in data]
    back = np.array([float(f"{m}e{e}") for m, e in printed], dtype=data.dtype)
    step = np.array([float(f"1e{int(e) - decimals}") for _, e in printed])
    spacing = np.spacing(np.abs(data)).astype(np.float64)
    if not np.all((back == data) & (spacing < step)):
        return None
    return np.array(
        [float(f"{m}e{int(e) + exponent}") for m, e in printed], dtype=np.float64
    )


def _printed_floats(
    data: np.ndarray,
    declared: tuple[str, int] | None,
    exponent: int,
    *,
    where: str,
) -> npt.NDArray[np.float64]:
    """Floating values as printed, times ``10**exponent`` (finite values only).

    A single-precision value is the nearest one to the printed number, which
    its declared precision gives back; without one it is widened as it stands.
    A double-precision value already is the double nearest the printed number,
    so only a scaled one is read back, and only from a fixed-point print (one
    printed with more decimals than the double holds, MALS DR2 ``FluxP``
    ``F24.18``, is that double's own value rounded to them, and is rebuilt
    from it): a scientific one (``E18``, more digits than a double holds) or
    an undeclared one is scaled as it stands, rounded once. Values that are not
    what their declared precision prints raise.
    """
    single = data.dtype.itemsize < 8
    if declared is None or not (single or exponent):
        return _scaled(data.astype(np.float64), exponent)
    form, decimals = declared
    if form == "E" and not single:
        return _scaled(data.astype(np.float64), exponent)
    read = _printed_fixed if form == "F" else _printed_scientific
    values = read(data, decimals, exponent)
    if values is None:
        raise RuntimeError(
            f"{where} is {data.dtype} declared with precision "
            f"{form}{decimals}, and holds values that precision does not "
            "identify, so the printed numbers cannot be recovered exactly. "
            "The VizieR schema may have changed."
        )
    return values


def _extract_masked_column(
    catalog: _NamedColumns,
    col_name: str,
    *,
    catalog_key: str,
    decimal_exponent: int = 0,
) -> np.ndarray:
    """A numeric table column as a plain float64 ndarray, masked entries -> NaN.

    Each value is the double nearest the number the catalogue prints, times
    ``10**decimal_exponent`` (-3 turns mJy into Jy), rounded once. An integer
    column and text are exact; a floating column is read back through the
    decimal precision VizieR declares for it (:func:`_printed_floats`). A
    fixed-point double printed with more decimals than it holds (MALS DR2
    ``FluxP``, ``F24.18``: every one of 3,960 served values in a 2 deg cone is
    its double's own value rounded to 18 decimals, CfA 2026-12-03) is rebuilt
    from the double and scaled from that text. The one number that is not
    recovered is a scaled double printed in scientific form with more digits
    than a double holds (MALS DR2 ``FluxTot``, ``E18``): it is the correctly
    rounded multiple of the parsed double.

    VizieR serves numbers as floating point or integer columns (WENSS
    ``Sint`` is ``int32``), each of which astroquery parses to a masked
    column whether or not any entry is masked. Every unmasked value is
    converted exactly: floats as above, and an integer must convert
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
    decimal_exponent : int, default=0
        Power of ten the values are multiplied by.

    Returns
    -------
    np.ndarray
        Plain (non-masked) float64 array with NaN where values were masked or
        non-finite.

    Raises
    ------
    TypeError
        If the column does not hold numbers that float64 represents exactly.
    RuntimeError
        If a floating value is not one its declared precision prints.
    """
    column = catalog[col_name]
    declared = _declared_precision(column)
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
        values = np.full(data.shape, np.nan, dtype=np.float64)
        finite = present & np.isfinite(data)
        values[finite] = _printed_floats(
            data[finite],
            declared,
            decimal_exponent,
            where=f"Catalog '{catalog_key}': column {col_name!r}",
        )
    elif kind in "iu":
        inexact = present & ~_float64_exact(data)
        if np.any(inexact):
            raise TypeError(
                f"Catalog '{catalog_key}': column {col_name!r} is {data.dtype} "
                f"and holds {int(np.count_nonzero(inexact))} integer(s) float64 "
                f"cannot represent exactly (e.g. {data[inexact][0]})."
            )
        values = _scaled(data.astype(np.float64), decimal_exponent)
    elif kind in "US":
        values = np.full(data.shape, np.nan, dtype=np.float64)
        try:
            values[present] = data[present].astype(np.float64)
        except ValueError as exc:
            raise TypeError(
                f"Catalog '{catalog_key}': column {col_name!r} holds text that "
                f"is not a number ({exc}). The VizieR schema may have changed."
            ) from exc
        if decimal_exponent:
            finite = np.isfinite(values)
            scale = Fraction(10) ** decimal_exponent
            values[finite] = [
                float(Fraction(text) * scale)
                for text in data[finite].astype(str).tolist()
            ]
    else:
        raise TypeError(
            f"Catalog '{catalog_key}': column {col_name!r} is {data.dtype}, not "
            "a number. The VizieR schema may have changed."
        )
    values[masked] = np.nan
    values[~np.isfinite(values)] = np.nan
    return values


def _meta(item: object) -> dict[str, object]:
    """The ``meta`` of a table or column, or an empty one if it has none."""
    meta: dict[str, object] | None = getattr(item, "meta", None)
    return {} if meta is None else meta


def _table_name(table: object) -> str:
    """The VizieR name astroquery records in a parsed table's ``meta``."""
    name = _meta(table).get("name")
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


def find_name_column(catalog: Table) -> str | None:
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


def find_id_column(catalog: Table) -> str | None:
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
    """A table column as a plain string ndarray, masked entries -> ``""``.

    A column that is not text (an integer identifier) gives each value's own
    text; only a text column can take ``""`` as its fill value.
    """
    column: Any = np.ma.array(catalog[col_name])
    if column.dtype.kind in "USO":
        return np.asarray(np.ma.filled(column, fill_value=""), dtype=str)
    text: np.ndarray = np.asarray(column.data).astype(str)
    text[np.broadcast_to(column.mask, text.shape)] = ""
    return text


def _no_extras() -> dict[str, np.ndarray]:
    """An empty :attr:`_VizierSources.extras`."""
    return {}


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
    # Further per-row arrays the load reports on or decides with (e.g. whether
    # a row's flux came from the fallback column), carried through every
    # filter in step with the rows.
    extras: Mapping[str, np.ndarray] = field(default_factory=lambda: _no_extras())

    @property
    def n_sources(self) -> int:
        return len(self.flux_jy)

    @property
    def catalog_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Each row's RA and Dec (rad) as the catalogue prints them, in its own
        frame: what a rule written in the catalogue's positions (a listed row,
        an image named by its centre) compares, whatever frame the load reads
        them in. ``ra_rad`` / ``dec_rad`` where the rows carry none."""
        return (
            self.extras.get("catalog_ra_rad", self.ra_rad),
            self.extras.get("catalog_dec_rad", self.dec_rad),
        )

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
            **{f"{_EXTRA}{name}": values for name, values in self.extras.items()},
        }


# Key prefix of :attr:`_VizierSources.extras` in :meth:`_VizierSources.arrays`.
_EXTRA = "extra:"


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
        extras={
            name.removeprefix(_EXTRA): values
            for name, values in arrays.items()
            if name.startswith(_EXTRA) and values is not None
        },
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
    row_limit_note: str | None = None,
    vizier_host: str,
    settings: tuple[str, ...] = (),
    reports: tuple[str, ...] = (),
):
    provenance = _build_point_catalog_provenance(
        info=info,
        flux_limit_jy=flux_limit,
        flux_jy=None,
        catalog_key=catalog_key,
        region=region,
        row_selection=row_selection,
        freq_mhz=_completeness_freq_mhz(info, _empty_vizier_sources(), freq_mhz),
        row_limit_note=row_limit_note,
        host=vizier_host,
        settings=settings,
        reports=reports,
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
    truncated: bool = False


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
    ``truncated`` is true when the server says it cut the rows off
    (``QUERY_STATUS="OVERFLOW"``). The answer is read as a stream, so a
    whole-catalogue answer is not held in memory twice.
    """
    if status_code != 200:
        return _VizierAnswer((f"HTTP status {status_code}",), (), False)
    errors: list[str] = []
    unknown: set[str] = set()
    has_rows = False
    truncated = False
    other_tables_with_rows: list[str] = []
    open_elements: list[ElementTree.Element] = []
    table = ""
    table_has_rows = False
    try:
        for event, element in ElementTree.iterparse(
            BytesIO(content), events=("start", "end")
        ):
            tag = _local_name(element.tag)
            if event == "start":
                if not open_elements and tag != "VOTABLE":
                    return _VizierAnswer(
                        (
                            "the answer is not a VOTable (root element "
                            f"{element.tag!r})",
                        ),
                        (),
                        False,
                    )
                open_elements.append(element)
                name = element.get("name", "")
                if tag == "TABLE":
                    table, table_has_rows = name, False
                elif tag == "INFO":
                    value = element.get("value", "")
                    if name.lower() == "error" or (
                        name == "QUERY_STATUS" and value.upper() == "ERROR"
                    ):
                        errors.append(value.strip() or "(no message)")
                    elif name == "QUERY_STATUS" and value.upper() == "OVERFLOW":
                        truncated = True
                    elif name.lower() == "warning":
                        match = _UNKNOWN_COLUMN.search(value) or _BAD_CONSTRAINT.search(
                            value
                        )
                        if match is not None and match["table"] == vizier_table:
                            unknown.add(match["column"])
                continue
            _ = open_elements.pop()
            if tag in {"TR", "STREAM"}:
                table_has_rows = True
            elif tag == "TABLE":
                if table_has_rows and table == vizier_table:
                    has_rows = True
                elif table_has_rows:
                    other_tables_with_rows.append(table)
            if open_elements:
                # Drop the element just read: nothing below reads it again.
                open_elements[-1].clear()
    except ElementTree.ParseError as exc:
        return _VizierAnswer((f"the answer is not a VOTable ({exc})",), (), False)
    return _VizierAnswer(
        tuple(errors),
        tuple(column for column in columns if column in unknown),
        has_rows,
        tuple(other_tables_with_rows),
        truncated,
    )


def _judge_answer(
    response: object, *, vizier_table: str, columns: tuple[str, ...]
) -> _VizierAnswer:
    """Read a raw answer, raising if it is an error, is not a catalogue answer
    at all (an outage page, HTML) or does not know a column it was asked for."""
    status_code = getattr(response, "status_code", None)
    content = getattr(response, "content", None)
    if not isinstance(status_code, int) or not isinstance(content, bytes):
        raise ValueError("VizieR returned no HTTP response")
    if status_code != 200:
        raise HTTPStatusError(status_code, "VizieR")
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
    return answer


class Vizier(VizierClass):
    """astroquery's VizieR client, without its answer cache and judging every
    answer that holds rows.

    astroquery keeps an HTTP 200 answer on disk for a week whatever it says, so
    an outage page would fail every retry until it expired; no answer is cached
    here. It also parses the rows of an answer without reading what the server
    says about them, so an answer that reports an error beside its rows (they
    are then not all of the rows) raises here, as does one whose HTTP status is
    not 200. An answer it parses to no rows is left to
    :func:`_check_empty_answer`.
    """

    # The table and columns the answers are judged for, set by the caller.
    judged_table: str = ""
    judged_columns: tuple[str, ...] = ()
    # Whether the server said that it cut the rows of the last parsed answer off.
    truncated: bool = False

    @override
    def _request(self, *args: Any, **kwargs: Any) -> Any:
        kwargs["cache"] = False
        client: Any = super()
        return client._request(*args, **kwargs)

    @override
    def _parse_result(self, response: Any, **kwargs: Any) -> Any:
        self.truncated = False
        client: Any = super()
        tables = client._parse_result(response, **kwargs)
        if tables:
            self.truncated = _judge_answer(
                response, vizier_table=self.judged_table, columns=self.judged_columns
            ).truncated
        return tables


def _check_empty_answer(
    response: object, *, vizier_table: str, columns: tuple[str, ...]
) -> None:
    """Accept the raw repeat of a query that came back empty, or raise.

    The repeat is accepted only if it is, on its own, a valid VOTable with no
    error, no unknown column in the table read, and no rows. A repeat with
    rows means the first answer (which astroquery parsed to nothing) was a
    different answer, typically a failed request, so it raises too.
    """
    answer = _judge_answer(response, vizier_table=vizier_table, columns=columns)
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
    judged_table: str
    judged_columns: tuple[str, ...]

    def query_region(
        self,
        coordinates: SkyCoordinate,
        *,
        catalog: list[str],
        radius: Quantity | None = None,
        width: Quantity | None = None,
        height: Quantity | None = None,
    ) -> list[Table]: ...

    def query_region_async(
        self,
        coordinates: SkyCoordinate,
        *,
        catalog: list[str],
        radius: Quantity | None = None,
        width: Quantity | None = None,
        height: Quantity | None = None,
    ) -> object: ...

    def get_catalogs(self, catalog: str) -> list[Table]: ...

    def get_catalogs_async(self, catalog: str) -> object: ...


@overload
def _query_vizier_region(
    v: _VizierQueries, sub: SkyRegion, vizier_table: str, *, raw: Literal[False]
) -> list[Table]: ...


@overload
def _query_vizier_region(
    v: _VizierQueries, sub: SkyRegion, vizier_table: str, *, raw: Literal[True]
) -> object: ...


def _query_vizier_region(
    v: _VizierQueries, sub: SkyRegion, vizier_table: str, *, raw: bool
) -> object:
    """One cone query that contains ``sub``; ``raw`` returns the HTTP response.

    A sky circle, coordinate range or sky rectangle is sent as the cone of
    :func:`enclosing_cone`, never
    as VizieR's own box, whose shape is not RadioSim's coordinate box; the
    loader's exact trim then decides which rows are in ``sub``.
    """
    query = v.query_region_async if raw else v.query_region
    cone = enclosing_cone(sub)
    return query(
        SkyCoord(ra=cone.ra_deg, dec=cone.dec_deg, unit="deg", frame="icrs"),
        radius=Angle(cone.radius_deg, unit="deg"),
        catalog=[vizier_table],
    )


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


def _vizier_flux_constraint(flux_limit: float, flux: CatalogFluxColumn) -> str | None:
    """The VizieR constraint on a flux column for ``flux_limit`` (Jy), or
    ``None`` to send none.

    A row is loaded exactly when its loaded flux, the double nearest the
    printed value in Jy, is at or above ``flux_limit`` (the local cut in
    :func:`_extract_vizier_sources`). The constraint never excludes such a row,
    and is a plain decimal number without exponent, which VizieR accepts on
    every number column:

    - an integer column (``flux.integer``) gets the least integer
      ``n`` whose loaded flux reaches ``flux_limit``, so the server selects
      exactly the rows the local cut keeps (VizieR rejects a fraction there);
    - a float column gets the limit in the catalog's unit (exactly), lowered by
      :data:`_FLUX_CONSTRAINT_MARGIN` of its magnitude and rounded down to
      :data:`_FLUX_CONSTRAINT_DECIMALS` decimal places, so the server may
      return a few rows a hair below the limit, which the local cut drops.

    A cut above :data:`_FLUX_CONSTRAINT_MAX` (in the catalog's unit) is sent as
    that bound; a cut below its negative is not sent.
    """
    exponent = flux.decimal_exponent
    quotient = Fraction(flux_limit) / Fraction(10) ** exponent
    if quotient > _FLUX_CONSTRAINT_MAX:
        return f">={_FLUX_CONSTRAINT_MAX}"
    if quotient < -_FLUX_CONSTRAINT_MAX:
        return None
    if flux.integer:
        # The double nearest n * 10**exponent never decreases as n grows, so the
        # least passing integer is at or below ceil(quotient), and it is
        # floor(quotient) or that: one integer lower falls short by at least
        # 10**exponent, more than half an ulp of ``flux_limit``.
        lowest = math.floor(quotient)
        if float(lowest * Fraction(10) ** exponent) < flux_limit:
            lowest += 1
        return f">={lowest}"
    lowered = quotient - abs(quotient) * _FLUX_CONSTRAINT_MARGIN
    scale = 10**_FLUX_CONSTRAINT_DECIMALS
    units = math.floor(lowered * scale)
    whole, fraction = divmod(abs(units), scale)
    digits = f"{fraction:0{_FLUX_CONSTRAINT_DECIMALS}d}".rstrip("0")
    sign = "-" if units < 0 else ""
    return f">={sign}{whole}" + (f".{digits}" if digits else "")


# Key of a fetched table's ``meta`` that says its rows stopped at ``max_rows``.
_ROW_LIMIT_META = "radiosim_row_limit"


def _stopped_at_row_limit(v: _VizierQueries, rows: Table, max_rows: int | None) -> bool:
    """Whether VizieR stopped the answer ``rows`` at ``max_rows`` rows.

    VizieR reports ``QUERY_STATUS="OVERFLOW"`` whenever it sends as many rows as
    the limit, also when exactly that many match (CfA and IDIA, 2026-12-01), so
    the row count says the same. An overflow without a limit raises: the rows
    are an unknown part of those that were asked for.
    """
    if max_rows:
        return len(rows) >= max_rows
    if getattr(v, "truncated", False):
        raise ValueError(
            "VizieR cut the answer off (QUERY_STATUS=OVERFLOW) after "
            f"{len(rows):,} rows although no max_rows was asked for; ask for "
            "a smaller region or a higher flux_limit"
        )
    return False


def _row_limit_note(rows: Table) -> str | None:
    """What :func:`_with_row_limit_note` recorded in ``rows``, if anything."""
    note = _meta(rows).get(_ROW_LIMIT_META)
    return note if isinstance(note, str) else None


def _with_row_limit_note(
    rows: Table, max_rows: int | None, n_stopped: int, n_queries: int
) -> Table:
    """Record in ``rows.meta`` that ``n_stopped`` queries stopped at ``max_rows``."""
    if n_stopped:
        queries = (
            "the query" if n_queries == 1 else f"{n_stopped} of {n_queries} queries"
        )
        _meta(rows)[_ROW_LIMIT_META] = (
            f"VizieR stopped {queries} at max_rows={max_rows}; the rows are not a "
            "complete sample and an identical request may return others"
        )
    return rows


def _stack_tables(tables: list[Table]) -> Table:
    """The rows of several answers of one table, in order."""
    vstack: Any = import_module("astropy.table").vstack

    if len(tables) == 1:
        return tables[0]
    for answer in tables:
        columns: Mapping[str, object] = getattr(answer, "columns", {})
        for column in columns.values():
            # How a blank is written in the VOTable (astropy has masked them).
            # A NaN null never equals another answer's, so astropy would warn
            # that the two conflict.
            _ = _meta(column).pop("values", None)
    return vstack(tables)


def check_row_limit(max_rows: int | None) -> None:
    """Refuse a VizieR ``max_rows`` of 0, a negative number or ``True``.

    astroquery reads a row limit of 0 as "no limit", so 0 downloaded the whole
    table past the full-catalogue guard. ``None`` means no row limit. The
    check needs only the argument, so callers that load later (the
    ``realistic_foreground`` recipe) run it before any request.
    """
    if max_rows is not None and (
        isinstance(max_rows, (bool, np.bool_)) or max_rows < 1
    ):
        raise ValueError(
            f"max_rows must be a positive integer, or None for no row limit; "
            f"got {max_rows!r}."
        )


def _fetch_vizier_catalog(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    flux: CatalogFluxColumn,
    flux_limit: float,
    region: SkyRegion | None,
    max_rows: int | None,
    allow_full_catalog: bool,
    row_rules: tuple[VizierRowRule, ...],
    repeats: VizierRepeatDetections | None,
    vizier_host: str,
    extra_columns: tuple[str, ...] = (),
    size_columns: tuple[str, ...] = (),
    index_columns: tuple[str, ...] = (),
) -> Table | None:
    """Fetch the rows VizieR selects from ``info.vizier_table``, or ``None``.

    Every request goes to ``vizier_host``, and the availability check probes
    that host.

    ``flux`` is the flux column of the load's ``flux_quantity``; the server
    cut is sent on it. A column with a ``fallback_column`` (GLEAM's fitted
    integrated flux, ``Fintwide`` where the fit is missing) is fetched with a
    second set of queries cut on the fallback column, of which only the rows
    whose ``flux.column`` is blank are kept: a row loads from ``flux.column``
    when it has a value there and from the fallback otherwise, so neither
    server cut drops a row the local cut keeps. ``max_rows`` applies to each
    query.

    ``repeats`` is the selection's repeat rule
    (:meth:`VizierCatalogEntry.resolve_repeat_detections`); its columns are
    requested too, as are ``size_columns`` (the load's size rule: after the
    spectral index, where the size columns have always been asked) and
    ``extra_columns``.

    Only the registry's one table is requested, so an answer never mixes in a
    sibling table of the same catalogue, and only a table of exactly that name
    is read. Each query is first made through astroquery's parsing call; an
    answer with rows is used exactly as it comes back. Astroquery parses a
    failed answer (HTTP error, outage page, error VOTable) to the same empty
    list as a genuine "no row matches", so a query that comes back empty is
    repeated raw and judged on that repeat alone (:func:`_check_empty_answer`).
    No answer is cached (:class:`Vizier`), so the repeat and any later retry ask
    the server again. An answer that stopped at ``max_rows`` is recorded in the
    table's ``meta`` (:data:`_ROW_LIMIT_META`); one the server cut off without
    being asked to raises.

    Invariant: ``None`` is returned, and a part of a union is skipped, only
    if one single VizieR answer was an HTTP 200 VOTable with no error, no
    warning that a requested or constrained column is unknown in
    ``info.vizier_table``, no row in that table, and no row in any other
    table. Every other sequence of answers either yields that table's rows
    from one answer or raises.
    """
    check_row_limit(max_rows)
    if region is None and max_rows is None and not allow_full_catalog:
        raise ValueError(
            f"Catalog '{catalog_key}' requires region=..., max_rows=..., or "
            "allow_full_catalog=True before downloading from VizieR."
        )

    logger.info(f"Fetching {info.description}")
    needed_cols = [info.ra_col, info.dec_col, *flux.columns]
    needed_cols.extend(index_columns)
    needed_cols.extend(size_columns)
    if info.freq_col:
        needed_cols.append(info.freq_col)
    if info.survey_parts is not None:
        needed_cols.extend(
            [info.survey_parts.column, info.survey_parts.key_flux_column]
        )
    if repeats is not None:
        needed_cols.extend([repeats.image_col, repeats.preferred_min_col])
        if repeats.extended_col is not None and repeats.size_col is not None:
            needed_cols.extend([repeats.extended_col, repeats.size_col])
    needed_cols.extend(rule.column for rule in row_rules)
    needed_cols.extend(extra_columns)
    # A rule may constrain a column read for another purpose (MALS DR2's
    # DistPtg is the repeat preference and the 1.1 deg cut): ask once.
    needed_cols = [str(c) for c in dict.fromkeys(needed_cols) if c]
    # The stated host, not astroquery's configured one: the client is built
    # for it, so every request of this load goes there.
    v: _VizierQueries = Vizier(
        columns=needed_cols, row_limit=max_rows or -1, vizier_server=vizier_host
    )
    require_service(
        "vizier", f"download catalog '{catalog_key}' from VizieR", host=vizier_host
    )
    logger.info("Downloading from VizieR...")

    # What was being asked of whom, for an error message.
    table = f"{vizier_host}, table {info.vizier_table!r}"
    asked = table
    rule_filters = {rule.column: rule.vizier_constraint for rule in row_rules}

    def ask(flux_column: str) -> tuple[Table | None, int, int]:
        """The rows of one set of queries cut on ``flux_column``, the number
        of queries that stopped at ``max_rows`` and the number of queries."""
        nonlocal asked
        # The row rules go to the server with the flux cut, so ``row_limit``
        # (``max_rows``) counts rows that pass every rule and the server's
        # flux cut, which may keep a few rows just below the limit (see
        # :func:`_vizier_flux_constraint`). It also counts rows the loader
        # drops afterwards (such a row, a repeat detection, or a survey part's
        # row whose source another part supplies), which are not replaced.
        flux_constraint = _vizier_flux_constraint(flux_limit, flux)
        v.column_filters = {
            **({} if flux_constraint is None else {flux_column: flux_constraint}),
            **rule_filters,
        }
        checked_columns = tuple(dict.fromkeys([*needed_cols, *v.column_filters]))
        v.judged_table, v.judged_columns = info.vizier_table, checked_columns

        if region is not None:
            all_tables: list[Table] = []
            atomic_regions = region._iter_atomic()
            n_stopped = 0
            for sub in atomic_regions:
                asked = f"{table}, {sub!r}"
                tables = _query_vizier_region(v, sub, info.vizier_table, raw=False)
                if tables:
                    all_tables.append(_require_table(tables, info))
                    n_stopped += _stopped_at_row_limit(v, all_tables[-1], max_rows)
                else:
                    # An errored part raises; only a genuinely empty one
                    # is skipped.
                    _check_empty_answer(
                        _query_vizier_region(v, sub, info.vizier_table, raw=True),
                        vizier_table=info.vizier_table,
                        columns=checked_columns,
                    )
            asked = table
            if not all_tables:
                return None, n_stopped, len(atomic_regions)
            return _stack_tables(all_tables), n_stopped, len(atomic_regions)

        asked = f"{table}, no region"
        tables = v.get_catalogs(info.vizier_table)
        if not tables:
            _check_empty_answer(
                v.get_catalogs_async(info.vizier_table),
                vizier_table=info.vizier_table,
                columns=checked_columns,
            )
            return None, 0, 1
        rows = _require_table(tables, info)
        return rows, int(_stopped_at_row_limit(v, rows, max_rows)), 1

    try:
        rows, n_stopped, n_queries = ask(flux.column)
        if flux.fallback_column is not None:
            fallback, fb_stopped, fb_queries = ask(flux.fallback_column)
            n_stopped += fb_stopped
            n_queries += fb_queries
            if fallback is not None:
                blank = ~np.isfinite(
                    _extract_masked_column(
                        fallback, flux.column, catalog_key=catalog_key
                    )
                )
                if np.any(blank):
                    kept = fallback[blank]
                    rows = kept if rows is None else _stack_tables([rows, kept])
        if rows is None:
            return None
        return _with_row_limit_note(rows, max_rows, n_stopped, n_queries)
    except (TypeError, AttributeError, NameError):
        # Programming errors are NOT relabeled as "schema may have changed":
        # they surface as the real bug they are. A network error (the builtin
        # ``ConnectionError`` and its subclasses included) is a fetch error and
        # is named below like any other.
        raise
    except Exception as e:
        status = http_error_status(e)
        if status is not None:
            # The request reached a server, which refused or failed it: that
            # is neither a missing connection nor anything about the schema.
            raise RuntimeError(
                f"Failed to fetch catalog '{catalog_key}' from VizieR ({asked}): "
                f"the server answered {http_status_text(status)}, not a "
                f"catalogue. The host is reachable but did not serve the "
                f"request; try again later or set another vizier_host."
            ) from e
        raise RuntimeError(
            f"Failed to fetch catalog '{catalog_key}' from VizieR ({asked}): {e}\n"
            f"If this is a network issue, check your connection. "
            f"If the error persists, the VizieR schema may have changed -- "
            f"please report at https://github.com/RRI-interferometry/RadioSim/issues"
        ) from e


class _NamedColumns(Protocol):
    """What :func:`_row_rule_mask` needs of a table: its length and columns."""

    def __len__(self) -> int: ...

    def __getitem__(self, name: str, /) -> object: ...


def _rule_passes(
    *,
    catalog_key: str,
    catalog: _NamedColumns,
    rule: VizierRowRule,
    rows: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    """Which of *catalog*'s rows satisfy ``rule`` (masked values fail).

    ``rows`` are the rows judged for blank or undocumented values of an
    exclusion rule's column (such a row raises); the returned mask covers
    every row.
    """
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
    return passes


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
        keep &= _rule_passes(
            catalog_key=catalog_key, catalog=catalog, rule=rule, rows=rows
        )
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


# Frequency units a VizieR frequency column is converted from, to Hz: the power
# of ten each is.
_FREQUENCY_UNIT_EXPONENT: dict[str, int] = {
    "Hz": 0,
    "kHz": 3,
    "MHz": 6,
    "GHz": 9,
}


def _catalog_frequencies_hz(
    catalog: _NamedColumns, col_name: str, *, catalog_key: str
) -> np.ndarray:
    """Each row's frequency from ``col_name``, in Hz, as the catalogue prints it.

    The value is converted from the column's VizieR unit (Hz, kHz, MHz or
    GHz). VizieR declares narrow floats such as ``F7.2`` as single precision,
    which cannot hold a printed value like 1381.01 (it reads back as
    1381.010009765625), so a value is read back through the decimal
    ``precision`` the column declares, giving the double nearest the printed
    value in Hz (:func:`_extract_masked_column`). A single-precision column
    that declares none cannot be recovered and raises, as does a column without
    a frequency unit. An integer column is exact as it stands; a column that
    does not hold numbers raises.
    """
    column: object = catalog[col_name]
    unit = str(getattr(column, "unit", None))
    if unit not in _FREQUENCY_UNIT_EXPONENT:
        raise RuntimeError(
            f"Catalog '{catalog_key}': frequency column {col_name!r} has unit "
            f"{unit!r} in the VizieR answer, not one of "
            f"{sorted(_FREQUENCY_UNIT_EXPONENT)}. The VizieR schema may have changed."
        )
    data = np.asarray(column)
    if (
        data.dtype.kind == "f"
        and data.dtype.itemsize < 8
        and _declared_precision(column) is None
    ):
        raise RuntimeError(
            f"Catalog '{catalog_key}': frequency column {col_name!r} is "
            f"{data.dtype} with no decimal precision declared, so its printed "
            "values cannot be recovered exactly."
        )
    # A masked value has no frequency: NaN, which the caller rejects.
    return _extract_masked_column(
        catalog,
        col_name,
        catalog_key=catalog_key,
        decimal_exponent=_FREQUENCY_UNIT_EXPONENT[unit],
    )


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


def _north_rotation_deg(positions: Any, frame: str) -> np.ndarray:
    """Position angle (deg, ICRS north through east) of ``frame``'s north at
    each of the ICRS ``positions`` (a ``SkyCoord``).

    Added to an angle the catalogue measures from its own frame's north, it
    gives the angle from ICRS north: 0 when the frame is ICRS. For FK5 it is
    at most 1.3e-5 deg within 60 deg of the equator and grows towards the pole,
    where the two frames' poles are 22 mas apart.
    """
    if frame == "icrs":
        return np.zeros(len(positions), dtype=np.float64)
    pole: Any = SkyCoord(0.0 * _DEGREE, 90.0 * _DEGREE, frame=frame).icrs
    angle = np.asarray(positions.position_angle(pole).deg, dtype=np.float64)
    return np.where(angle > 180.0, angle - 360.0, angle)


def _extract_vizier_sources(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    catalog: Table,
    flux: CatalogFluxColumn,
    flux_limit: float,
    freq_mhz: float,
    row_rules: tuple[VizierRowRule, ...],
    repeats: VizierRepeatDetections | None,
    outer_column: str | None = None,
    report_masks: Mapping[str, tuple[VizierRowRule, ...]] | None = None,
    sizes: SizeRule | None = None,
    index_rule: IndexRule | None = None,
    position_frame: str,
    polarization: CatalogPolarization | None = None,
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

    if not is_sexagesimal and len(catalog) > 0:
        sample_ra = catalog[0][info.ra_col]
        if isinstance(sample_ra, (str, np.str_)):
            try:
                _ = float(sample_ra)
            except ValueError:
                is_sexagesimal = True
                logger.debug(f"{catalog_key}: auto-detected sexagesimal coordinates")

    for column in flux.columns:
        served = np.asarray(catalog[column]).dtype
        if (served.kind in "iu") != flux.integer:
            declared = "an integer" if flux.integer else "a float"
            raise RuntimeError(
                f"Catalog '{catalog_key}': VizieR served {column!r} as {served}, "
                f"but the registry declares {declared} column, whose flux "
                "constraint was sent. The VizieR schema may have changed."
            )
    # The double nearest the printed value in Jy. The cut: a row loads exactly
    # when it is at or above the limit, so a row printed at the limit typed
    # loads. The server's cut is never stricter (:func:`_vizier_flux_constraint`)
    # and may return rows just below it, which are dropped here.
    flux_jy_raw = _extract_masked_column(
        catalog,
        flux.column,
        catalog_key=catalog_key,
        decimal_exponent=flux.decimal_exponent,
    )
    # Where the column is blank, the fallback column (GLEAM: Fintwide where
    # the fitted Fintfit200 is missing); such rows are marked.
    from_fallback = np.zeros(len(flux_jy_raw), dtype=np.bool_)
    if flux.fallback_column is not None:
        fallback = _extract_masked_column(
            catalog,
            flux.fallback_column,
            catalog_key=catalog_key,
            decimal_exponent=flux.decimal_exponent,
        )
        from_fallback = ~np.isfinite(flux_jy_raw) & np.isfinite(fallback)
        flux_jy_raw = np.where(from_fallback, fallback, flux_jy_raw)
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
        sc = SkyCoord(
            ra_strs, dec_strs, unit=(_HOURANGLE, _DEGREE), frame=position_frame
        )
    else:
        ra_raw = _extract_masked_column(catalog, info.ra_col, catalog_key=catalog_key)
        dec_raw = _extract_masked_column(catalog, info.dec_col, catalog_key=catalog_key)
        coord_ok = flux_valid & np.isfinite(ra_raw) & np.isfinite(dec_raw)
        sc = SkyCoord(
            ra=ra_raw[coord_ok] * _DEGREE,
            dec=dec_raw[coord_ok] * _DEGREE,
            frame=position_frame,
        )
        flux_valid = coord_ok

    printed: Any = sc
    catalog_ra_rad = np.asarray(printed.ra.rad, dtype=np.float64)
    catalog_dec_rad = np.asarray(printed.dec.rad, dtype=np.float64)
    if position_frame != "icrs":
        sc = sc.icrs

    flux_jy = flux_jy_raw[flux_valid]
    n = len(flux_jy)
    if n == 0:
        return _empty_vizier_sources()

    valid_indices = np.where(flux_valid)[0]
    name_col = find_name_column(catalog)
    source_name = (
        _extract_text_column(catalog, name_col)[valid_indices]
        if name_col is not None
        else None
    )
    id_col = find_id_column(catalog)
    source_id = (
        _extract_text_column(catalog, id_col)[valid_indices]
        if id_col is not None
        else None
    )
    if source_id is None and source_name is not None:
        source_id = source_name.copy()

    # A query that only decides which rows load (a selection report, the
    # preferred entries of duplicates) reads no index: NaN, never loaded.
    alpha_arr = np.full(n, np.nan, dtype=np.float64)
    index_extras: dict[str, np.ndarray] = {}
    if index_rule is not None:
        index_columns = {
            column: _extract_masked_column(catalog, column, catalog_key=catalog_key)[
                valid_indices
            ]
            for column in index_rule.columns
        }
        alpha_arr, index_code, index_error = assign_indices(
            index_rule, index_columns, n
        )
        index_extras = {"index_code": index_code, "index_error": index_error}

    gauss_major = None
    gauss_minor = None
    gauss_pa = None
    size_extras: dict[str, np.ndarray] = {}
    if sizes is not None:
        limit_cols = {sizes.sizes.major_limit_col, sizes.sizes.minor_limit_col}
        numeric = {
            column: _extract_masked_column(catalog, column, catalog_key=catalog_key)[
                valid_indices
            ]
            for column in sizes.columns
            if column not in limit_cols
        }
        flags = {
            column: np.char.strip(_extract_text_column(catalog, column)[valid_indices])
            == "<"
            for column in sizes.columns
            if column in limit_cols
        }
        loaded = load_sizes(sizes, numeric, flags, catalog=f"Catalog '{catalog_key}'")
        gauss_major, gauss_minor = loaded.major, loaded.minor
        # A row without an extent has no orientation to turn.
        gauss_pa = np.where(
            loaded.major > 0.0,
            loaded.pa + _north_rotation_deg(sc, position_frame),
            loaded.pa,
        )
        size_extras = {
            "size_case": loaded.case,
            "size_limit_major": loaded.limit_major,
            "size_limit_minor": loaded.limit_minor,
        }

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

    extras: dict[str, np.ndarray] = {
        "catalog_ra_rad": catalog_ra_rad,
        "catalog_dec_rad": catalog_dec_rad,
        **size_extras,
        **index_extras,
    }
    if polarization is not None:
        stokes_q, stokes_u, case = load_linear_polarization(
            polarization,
            flux_jy=_extract_masked_column(
                catalog,
                polarization.flux_col,
                catalog_key=catalog_key,
                decimal_exponent=polarization.decimal_exponent,
            )[valid_indices],
            angle_deg=_extract_masked_column(
                catalog, polarization.angle_col, catalog_key=catalog_key
            )[valid_indices],
            north_rotation_deg=_north_rotation_deg(sc, position_frame),
            catalog=f"Catalog '{catalog_key}'",
        )
        extras.update(stokes_q=stokes_q, stokes_u=stokes_u, polarization_case=case)
    for name, rules in (report_masks or {}).items():
        mask = np.ones(len(catalog), dtype=np.bool_)
        for rule in rules:
            mask &= _rule_passes(
                catalog_key=catalog_key, catalog=catalog, rule=rule, rows=flux_valid
            )
        extras[name] = mask[valid_indices]
    if outer_column is not None:
        extras["outer_distance"] = _extract_masked_column(
            catalog, outer_column, catalog_key=catalog_key
        )[valid_indices]
    if flux.fallback_column is not None:
        extras["flux_fallback"] = from_fallback[valid_indices]
    if info.survey_parts is not None:
        extras["part_key_flux"] = np.rint(
            _extract_masked_column(
                catalog, info.survey_parts.key_flux_column, catalog_key=catalog_key
            )[valid_indices]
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
        extras=extras,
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
    parsed positions) and the row's ``key_flux_column`` value (an integer in
    that column's unit), whatever flux quantity the load uses."""
    ra_rad, dec_rad = sources.catalog_positions
    ra_cs = np.rint(np.rad2deg(ra_rad) * (360_000.0 / 15.0))
    dec_ds = np.rint(np.rad2deg(dec_rad) * 36_000.0)
    flux = sources.extras["part_key_flux"]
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
) -> tuple[_VizierSources, int]:
    """Apply ``repeats`` (the selection's repeat rule): keep one image of each
    repeat group; also return how many groups the noise rule decided.

    Each group of repeat detections (:func:`_repeat_groups`) keeps only its
    rows from the image of the row with the smallest preference value; on a
    tie, the image whose name sorts first, so the choice does not depend on
    the order VizieR returns rows in. With ``repeats.winner_noise_ratio``, a
    row whose image's noise exceeds that ratio times the quietest member
    image's noise is not a candidate (a group's quietest image always is). A row with no repeat is its own group
    and is kept. With image centres, a kept row is then dropped when a nearer
    image covers it (:func:`_covered_by_nearer_image`).
    """
    image = sources.image
    preference = sources.preference
    radius = sources.match_radius_arcsec
    if repeats is None or image is None or preference is None or radius is None:
        return sources, 0
    if sources.n_sources == 0:
        return sources, 0
    # The images are named by their centres in the catalogue's own positions.
    ra_rad, dec_rad = sources.catalog_positions
    labels = _repeat_groups(ra_rad, dec_rad, image, radius)
    _, group = np.unique(labels, return_inverse=True)

    def winners(*keys: np.ndarray) -> np.ndarray:
        order = np.lexsort((image, preference, *keys, group))
        starts = np.ones(len(order), dtype=np.bool_)
        starts[1:] = group[order][1:] != group[order][:-1]
        return image[order[starts]]

    kept_image = winners()
    n_noise_decided = 0
    if repeats.winner_noise_ratio is not None and repeats.image_noise:
        noise_of = dict(zip(repeats.image_centres, repeats.image_noise, strict=True))
        row_noise = np.array(
            [noise_of.get(str(name), np.nan) for name in image], dtype=np.float64
        )
        if not np.all(np.isfinite(row_noise)):
            unknown = sorted({str(n) for n in image[~np.isfinite(row_noise)]})
            raise RuntimeError(
                f"Catalog '{catalog_key}': rows name image(s) {unknown[:5]} that "
                "are not among the catalog's image centres, so their noise is "
                "unknown. The catalogue may have changed."
            )
        quietest = np.full(int(group.max()) + 1, np.inf)
        np.minimum.at(quietest, group, row_noise)
        too_noisy = row_noise > repeats.winner_noise_ratio * quietest[group]
        nearest = kept_image
        kept_image = winners(too_noisy)
        n_noise_decided = int(np.count_nonzero(kept_image != nearest))
    keep = image == kept_image[group]
    n_dropped = int(np.count_nonzero(~keep))
    n_covered = 0
    if repeats.image_centres:
        covered = keep & _covered_by_nearer_image(
            catalog_key=catalog_key,
            ra_rad=ra_rad,
            dec_rad=dec_rad,
            image=image,
            group=group.astype(np.intp),
            repeats=repeats,
        )
        n_covered = int(np.count_nonzero(covered))
        keep &= ~covered
    if n_dropped == 0 and n_covered == 0:
        return sources, n_noise_decided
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
    return _sources_from_arrays(kept), n_noise_decided


def _without_images(
    sources: _VizierSources, names: frozenset[str]
) -> tuple[_VizierSources, _VizierSources]:
    """``sources`` without the rows of the images ``names``, and those rows."""
    image = sources.image
    if image is None or not names:
        return sources, _empty_vizier_sources()
    dropped = np.isin(np.asarray(image).astype(str), sorted(names))
    if not np.any(dropped):
        return sources, _empty_vizier_sources()
    arrays = sources.arrays()
    kept = {name: None if v is None else v[~dropped] for name, v in arrays.items()}
    gone = {name: None if v is None else v[dropped] for name, v in arrays.items()}
    return _sources_from_arrays(kept), _sources_from_arrays(gone)


def _pointing_exclusions(
    *,
    info: VizierCatalogEntry,
    selection: str | None,
    repeats: VizierRepeatDetections | None,
    flagged_pointings: str | None,
    max_pointing_noise_ujy: float | None,
) -> tuple[frozenset[str], frozenset[str]]:
    """The images a load drops: those the authors flag for ``selection``
    (under ``flagged_pointings="exclude"``) and those noisier than
    ``max_pointing_noise_ujy``; and the images flagged for ``selection``."""
    flagged = frozenset(
        image.name for image in info.flagged_images if selection in image.selections
    )
    dropped: set[str] = set(flagged) if flagged_pointings == "exclude" else set()
    if max_pointing_noise_ujy is not None and repeats is not None:
        dropped.update(
            name
            for name, noise in zip(
                repeats.image_centres, repeats.image_noise, strict=True
            )
            if noise > max_pointing_noise_ujy
        )
    return frozenset(dropped), flagged


def _pointing_report(
    *,
    repeats: VizierRepeatDetections | None,
    flagged: frozenset[str],
    flagged_pointings: str | None,
    max_pointing_noise_ujy: float | None,
    excluded: _VizierSources,
    sources: _VizierSources,
    n_noise_decided: int,
) -> str:
    """Which flagged or noisy pointings the loaded rows come from, and what was
    dropped (no '; ' inside: the provenance notes are joined with it)."""
    image = (
        np.zeros(0, dtype=str)
        if sources.image is None
        else np.asarray(sources.image).astype(str)
    )
    flux = np.asarray(sources.flux_jy, dtype=np.float64)

    def rows_and_flux(names: set[str] | frozenset[str]) -> str:
        parts: list[str] = []
        for name in sorted(names):
            mask = image == name
            if np.any(mask):
                parts.append(
                    f"{name} {int(np.count_nonzero(mask)):,} rows "
                    f"{float(np.sum(flux[mask])):.6g} Jy"
                )
        return ", ".join(parts) if parts else "none"

    parts: list[str] = []
    if flagged_pointings is not None:
        parts.append(
            f"flagged_pointings={flagged_pointings}: "
            + (
                f"dropped {excluded.n_sources:,} rows "
                f"({float(np.sum(excluded.flux_jy)):.6g} Jy) of the flagged and "
                "too noisy pointings"
                if excluded.n_sources
                else "dropped no row"
            )
            + f", loaded rows from flagged pointings: {rows_and_flux(flagged)}"
        )
    if repeats is not None and repeats.image_noise and image.size:
        noise_of = dict(zip(repeats.image_centres, repeats.image_noise, strict=True))
        present = sorted(set(image.tolist()), key=lambda n: -noise_of.get(n, 0.0))
        noisiest = present[:3]
        parts.append(
            "noisiest loaded pointings: "
            + ", ".join(
                f"{name} (noise {noise_of.get(name, float('nan')):g}) "
                f"{int(np.count_nonzero(image == name)):,} rows "
                f"{float(np.sum(flux[image == name])):.6g} Jy"
                for name in noisiest
            )
        )
    if max_pointing_noise_ujy is not None:
        parts.append(f"max_pointing_noise_ujy={max_pointing_noise_ujy:g}")
    if repeats is not None and repeats.winner_noise_ratio is not None:
        parts.append(
            f"the noise rule (winner_noise_ratio "
            f"{repeats.winner_noise_ratio:g}) chose another pointing than the "
            f"nearest-centre one in {n_noise_decided:,} repeat groups"
        )
    return ", ".join(parts)


def _with_winner_noise_ratio(
    catalog_key: str,
    repeats: VizierRepeatDetections | None,
    ratio: float | None,
) -> VizierRepeatDetections | None:
    """``repeats`` with its repeat winner's noise ratio set to ``ratio``
    (``None`` keeps the registry's: 3 for MALS DR1, none for DR2)."""
    if ratio is None:
        return repeats
    if repeats is None or not repeats.image_noise:
        raise ValueError(
            f"Catalog '{catalog_key}': winner_noise_ratio applies only to a "
            "catalogue whose images have a noise (MALS)"
        )
    if isinstance(ratio, (bool, np.bool_)) or not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(
            f"winner_noise_ratio must be a finite positive number, got {ratio!r}"
        )
    return repeats.model_copy(update={"winner_noise_ratio": float(ratio)})


def _without_image_centres(
    repeats: VizierRepeatDetections | None, names: frozenset[str]
) -> VizierRepeatDetections | None:
    """``repeats`` whose coverage rule no longer counts the images ``names``
    (dropped images claim no sky)."""
    if repeats is None or not names or not repeats.image_centres:
        return repeats
    keep = [i for i, name in enumerate(repeats.image_centres) if name not in names]
    update: dict[str, object] = {
        "image_centres": tuple(repeats.image_centres[i] for i in keep)
    }
    if repeats.image_noise:
        update["image_noise"] = tuple(repeats.image_noise[i] for i in keep)
    return repeats.model_copy(update=update)


# =========================================================================
# Core VizieR loader (module-level function)
# =========================================================================


def _selection_report(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    flux: CatalogFluxColumn,
    flux_limit: float,
    region: SkyRegion | None,
    max_rows: int | None,
    allow_full_catalog: bool,
    selection: str | None,
    vizier_host: str,
    freq_mhz: float,
    position_frame: str,
    selected: _VizierSources,
) -> str | None:
    """What ``selection`` removed against the catalogue's ``all`` selection.

    For a catalogue with an ``all`` selection, a second query asks for the
    rows ``all`` keeps at the same flux limit and region (the request an
    ``all`` load makes). Every row the stated selection keeps is one of them,
    so the rows and flux it removed are the difference between the two
    loads' rows in the region (``selected``) before the repeat and
    survey-part rules, in the load's ``flux_quantity``. A catalogue without
    ``all`` (MALS DR1, whose selections are its spectral windows) gives
    ``None``.
    """
    if selection is None or "all" not in info.row_selections:
        return None
    if selection == "all":
        return "row_selection=all removed no row"
    all_rules = info.resolve_row_rules("all")
    all_repeats = info.resolve_repeat_detections("all")
    outer = info.outer_flux_report
    table = _fetch_vizier_catalog(
        catalog_key=catalog_key,
        info=info,
        flux=flux,
        flux_limit=flux_limit,
        region=region,
        max_rows=max_rows,
        allow_full_catalog=allow_full_catalog,
        row_rules=all_rules,
        repeats=all_repeats,
        vizier_host=vizier_host,
        extra_columns=() if outer is None else (outer.column,),
    )
    every = _empty_vizier_sources()
    if table is not None:
        every = _extract_vizier_sources(
            catalog_key=catalog_key,
            info=info,
            catalog=table,
            flux=flux,
            flux_limit=flux_limit,
            freq_mhz=freq_mhz,
            row_rules=all_rules,
            # The rows only are counted; the repeat rule is not applied.
            repeats=None,
            position_frame=position_frame,
        )
        every = _apply_region_and_dedup(sources=every, region=region)
    n_removed = every.n_sources - selected.n_sources
    flux_all = float(np.sum(every.flux_jy))
    flux_removed = flux_all - float(np.sum(selected.flux_jy))
    report = (
        f"row_selection={selection} removed {n_removed:,} of {every.n_sources:,} "
        f"rows ({flux_removed:.6g} of {flux_all:.6g} Jy) that row_selection=all "
        "keeps at this flux limit and region, before the repeat and survey-part "
        "rules"
    )
    if table is not None and _row_limit_note(table) is not None:
        report += (
            f" (the comparison query stopped at max_rows={max_rows}, so the "
            "difference is not a count of what the selection removed)"
        )
    logger.info(f"Catalog '{catalog_key}': {report}.")
    return report


def _concat_sources(first: _VizierSources, second: _VizierSources) -> _VizierSources:
    """The rows of two :class:`_VizierSources` of one catalogue, in order."""
    if second.n_sources == 0:
        return first
    if first.n_sources == 0:
        return second
    a, b = first.arrays(), second.arrays()
    joined: dict[str, np.ndarray | None] = {}
    for name in dict.fromkeys([*a, *b]):
        x, y = a.get(name), b.get(name)
        joined[name] = None if x is None or y is None else np.concatenate([x, y])
    return _sources_from_arrays(joined)


def _with_duplicate_partners(
    *,
    catalog_key: str,
    info: VizierCatalogEntry,
    rule: DuplicatePartnerRule,
    flux: CatalogFluxColumn,
    flux_limit: float,
    freq_mhz: float,
    region: SkyRegion | None,
    max_rows: int | None,
    allow_full_catalog: bool,
    selection: str | None,
    vizier_host: str,
    position_frame: str,
    sources: _VizierSources,
    sizes: SizeRule | None = None,
    index_rule: IndexRule | None = None,
) -> tuple[_VizierSources, str]:
    """``sources`` plus the other entries of duplicates whose preferred entry
    is an empty island or fails ``selection``, and a report of them.

    Two further queries: the preferred entries in the area, whatever their
    flux (an empty island has zero flux) and selection; and the other
    entries that pass the selection's ``partner_rules`` (its own rules when
    it has none) and the flux limit. An other entry is
    added when a preferred entry lies within ``rule.radius_arcsec`` and the
    nearest such one is an empty island or fails the selection.
    """
    chosen_selection = info.row_selections[selection] if selection is not None else None
    chosen = chosen_selection.rules if chosen_selection is not None else ()
    partner_rules = (
        chosen_selection.partner_rules
        if chosen_selection is not None and chosen_selection.partner_rules is not None
        else chosen
    )
    preferred_rule = VizierRowRule(
        column=rule.flag_column,
        keep_values=(rule.preferred_value,),
        description="preferred entry of a duplicated component",
    )
    other_rule = VizierRowRule(
        column=rule.flag_column,
        keep_values=(rule.other_value,),
        description="other entry of a duplicated component",
    )
    empty_rule = VizierRowRule(
        column=rule.empty_column,
        keep_values=(rule.empty_value,),
        description="empty island",
    )
    others_kept = [r for r in info.required_row_rules if r.column != rule.flag_column]

    def fetch(
        rules: tuple[VizierRowRule, ...],
        limit: float,
        masks: Mapping[str, tuple[VizierRowRule, ...]] | None,
        row_sizes: SizeRule | None,
        row_index: IndexRule | None,
    ) -> _VizierSources:
        table = _fetch_vizier_catalog(
            catalog_key=catalog_key,
            info=info,
            flux=flux,
            flux_limit=limit,
            region=region,
            max_rows=max_rows,
            allow_full_catalog=allow_full_catalog,
            row_rules=rules,
            repeats=None,
            vizier_host=vizier_host,
            extra_columns=(
                rule.empty_column,
                *(r.column for r in chosen),
                *(r.column for r in partner_rules),
            ),
            size_columns=() if row_sizes is None else row_sizes.columns,
            index_columns=() if row_index is None else row_index.columns,
        )
        if table is None:
            return _empty_vizier_sources()
        return _extract_vizier_sources(
            catalog_key=catalog_key,
            info=info,
            catalog=table,
            flux=flux,
            flux_limit=limit,
            freq_mhz=freq_mhz,
            row_rules=rules,
            repeats=None,
            report_masks=masks,
            sizes=row_sizes,
            index_rule=row_index,
            position_frame=position_frame,
        )

    # Every flux, even zero or negative (an empty island's is 0).
    preferred = fetch(
        (*others_kept, preferred_rule),
        -1e300,
        {"selection_pass": chosen, "empty": (empty_rule,)},
        None,
        None,
    )
    partners = fetch(
        (*others_kept, other_rule, *partner_rules), flux_limit, None, sizes, index_rule
    )
    add = np.zeros(partners.n_sources, dtype=np.bool_)
    if preferred.n_sources and partners.n_sources:
        radius = np.deg2rad(rule.radius_arcsec / 3600.0)
        pref_xyz = _unit_vectors(preferred.ra_rad, preferred.dec_rad)
        part_xyz = _unit_vectors(partners.ra_rad, partners.dec_rad)
        cosines = part_xyz @ pref_xyz.T
        nearest = np.argmax(cosines, axis=1)
        within = cosines[np.arange(partners.n_sources), nearest] >= np.cos(radius)
        unusable = preferred.extras["empty"] | ~preferred.extras["selection_pass"]
        add = within & unusable[nearest]
    added = _sources_from_arrays(
        {
            name: None if values is None else values[add]
            for name, values in partners.arrays().items()
        }
    )
    # Count only the entries the load keeps: the server answers a cone that
    # encloses the region, so some may lie outside it.
    added = _apply_region_and_dedup(sources=added, region=region)
    n_added = added.n_sources
    if n_added:
        report = (
            f"load_duplicate_partners added {n_added:,} other entries "
            f"({float(np.sum(added.flux_jy)):.6g} Jy) whose preferred entry is an "
            f"empty island or fails row_selection={selection}, so the sample no "
            "longer equals the authors' published one"
        )
    else:
        report = (
            "load_duplicate_partners added no other entry: no preferred entry "
            f"here is an empty island or fails row_selection={selection} with "
            "another entry that passes it, so the sample is the selection's own"
        )
    logger.warning(f"Catalog '{catalog_key}': {report}.")
    return _concat_sources(sources, added), report


def _with_coverage_noise_ratio(
    catalog_key: str,
    repeats: VizierRepeatDetections | None,
    ratio: float | None,
) -> VizierRepeatDetections | None:
    """``repeats`` with its coverage rule's noise ratio set to ``ratio``.

    ``None`` keeps the registry's starting value. A ratio for a catalogue
    without a noise-aware coverage rule is refused, as is a ratio that is not
    a finite positive number.
    """
    if ratio is None:
        return repeats
    if repeats is None or repeats.claim_noise_ratio is None:
        raise ValueError(
            f"Catalog '{catalog_key}': coverage_noise_ratio applies only to a "
            "catalogue whose repeat rule takes each piece of sky from one "
            "image by noise (MALS)"
        )
    if isinstance(ratio, (bool, np.bool_)) or not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(
            f"coverage_noise_ratio must be a finite positive number, got {ratio!r}"
        )
    return repeats.model_copy(update={"claim_noise_ratio": float(ratio)})


def _outer_flux_report(
    catalog_key: str, outer: OuterFluxReport, sources: _VizierSources
) -> str:
    """How many loaded rows, and how much flux, lie beyond ``outer.max_value``
    of their pointing centre; logged when any do."""
    distance = sources.extras.get("outer_distance")
    beyond = np.zeros(sources.n_sources, dtype=np.bool_)
    if distance is not None:
        beyond = distance > outer.max_value
    flux_beyond = float(np.sum(sources.flux_jy[beyond]))
    flux_total = float(np.sum(sources.flux_jy))
    report = (
        f"{flux_beyond:.6g} Jy of {flux_total:.6g} Jy ({int(np.count_nonzero(beyond)):,} "
        f"of {sources.n_sources:,} rows) loaded beyond {outer.max_value:g} "
        f"{outer.unit} of the pointing centre ({outer.column}), {outer.statement}"
    )
    if np.any(beyond):
        logger.warning(f"Catalog '{catalog_key}': {report}.")
    return report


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
    flux_limit: float | None = None,
    brightness_conversion: str = "rayleigh-jeans",
    *,
    precision: PrecisionConfig,
    region: SkyRegion | None = None,
    max_rows: int | None = None,
    allow_full_catalog: bool = False,
    row_selection: str | None = None,
    vizier_host: str,
    flux_quantity: str | None = None,
    coverage_noise_ratio: float | None = None,
    load_duplicate_partners: bool = False,
    source_sizes: str | None = None,
    size_upper_limits: str | None = None,
    limit_sizes_with_angle: str | None = None,
    resolved_test: str | None = None,
    resolved_error_multiple: float | None = None,
    spectral_index: str | None = None,
    fixed_spectral_index: float | None = None,
    missing_spectral_index: float | None = None,
    max_spectral_index_error: float | None = None,
    min_signal_to_noise: float | None = None,
    max_pointing_distance_arcmin: float | None = None,
    report_frequencies_hz: Any = None,
    winner_noise_ratio: float | None = None,
    flagged_pointings: str | None = None,
    max_pointing_noise_ujy: float | None = None,
    position_frame: str | None = None,
    linear_polarization: str | None = None,
) -> SkyModel:
    """
    Load a point-source catalog from VizieR using unified metadata.

    This private helper is called by all public load_*() VizieR wrappers.
    It handles flux unit conversion (mJy->Jy), coordinate parsing
    (decimal/sexagesimal, ICRS/FK5/FK4), and spectral index extraction.

    Parameters
    ----------
    catalog_key : str
        Key into ``VIZIER_POINT_CATALOGS`` (e.g. "vlssr", "nvss").
    flux_limit : float
        Required, with no default (``None`` raises, naming the column the cut
        applies to, its frequency and the faintest value the catalogue lists).
        Flux cut in Jy: a row loads exactly when its loaded flux (the double
        nearest the catalogue's printed value in Jy) is at or above it, so a
        row printed at the limit loads. Any finite number: 0 keeps every
        row with a non-negative flux, a positive limit below the catalogue's
        resolution every row with a positive one, and a negative limit also
        the catalogue's negative fluxes down to it. The server is sent a cut
        that is never stricter (an integer for an integer flux column); a
        non-finite limit raises.
    brightness_conversion : str, default="rayleigh-jeans"
        Conversion method: "planck" or "rayleigh-jeans".
    region : SkyRegion, optional
        If given, only sources inside this sky region are loaded. Each part
        of the region is sent to VizieR as one cone that contains it
        with a margin (:func:`~radiosim.core.sky.support.server_region.enclosing_cone`),
        never as VizieR's own box; the client-side trim
        :func:`~radiosim.core.sky.support.region_filter.apply_point_region_filter`
        alone decides which rows are inside (with union deduplication when
        the region is a union).
    max_rows : int, optional
        Maximum number of rows VizieR returns per query, a positive integer
        (0 and negative values raise). The server's flux
        cut and the catalog's row rules are applied by the server first, so
        it counts rows that pass them. The server's flux cut is never stricter
        than ``flux_limit`` but may be looser: on a float column it is lowered
        by a part in 2**21 of the limit, and VizieR rounds a cut on a column
        it prints to a fixed number of decimals to those decimals, so rows up
        to half a printed unit below the limit can be returned and counted.
        A load whose query stopped at it warns, and its provenance ``notes``
        say so: such a load is not a complete sample, and an identical request
        may return other rows, or the same in another order.
        Rows the loader drops after the query are counted but not replaced,
        so a load can hold fewer rows: rows of the server's cone outside the
        region, such rows below the limit, repeat
        detections of another image (``repeat_detections``, MALS) and the rows
        of a survey part whose source another part supplies (``survey_parts``,
        WENSS).
    vizier_host : str
        The VizieR server to ask, a host name such as
        ``"vizier.cfa.harvard.edu"``; required, with no default. Every request
        of the load goes to ``https://<vizier_host>/viz-bin/...``, whatever
        astroquery's own configuration names; the availability check probes
        it and the model's ``provenance.notes`` record it.
    row_selection : str
        Name of one of the catalog's ``row_selections`` (registry metadata).
        Required, with no default, for a catalogue that offers more than one
        (``None`` raises, naming each). A catalog's
        ``required_row_rules`` (e.g. VLASS's duplicate rule) always apply.
        Catalogs without named selections accept only ``None``.
    flux_quantity : {"integrated", "peak"}
        Which flux density the rows load: the catalogue's integrated (total)
        flux density or its peak brightness (registry ``fluxes``). Required,
        with no default; a quantity the catalogue does not publish raises. The
        flux cut applies to the selected quantity. GLEAM's integrated flux is
        the fitted 200 MHz flux where the fit exists and the wideband
        ``Fintwide`` elsewhere; how many rows used ``Fintwide`` is reported
        and recorded in the provenance ``notes``.
    position_frame : {"fk5", "icrs"}
        The celestial frame the table's J2000 positions, and any position
        angle it gives, are read in. Required, with no default, on every
        J2000 table: VizieR declares its ``RAJ2000``/``DEJ2000`` columns FK5,
        while the survey papers say J2000 at most. ``fk5`` rotates the positions
        and angles to ICRS (at most 32 mas); ``icrs`` takes them as they
        stand. Refused for 3C, whose B1950 positions are FK4.
    coverage_noise_ratio : float, optional
        For a catalogue whose repeat rule takes each piece of sky from one
        image (MALS): an image claims a row only if its noise is at most this
        many times the noise of the row's own image. ``None`` uses the
        release's starting value (MALS DR1 3, MALS DR2 5); the value used is
        recorded in the provenance ``notes``. Refused for any other
        catalogue.
    load_duplicate_partners : bool, default=False
        For a catalogue that lists a component twice and marks the authors'
        preferred entry (``duplicate_partners``, VLASS): True also loads the
        other entry where the preferred one is an empty island or fails the
        row selection and the other would pass it, so such a source is not
        lost; the sample then no longer equals a published one. Off unless
        written; recorded in the provenance ``notes`` with the rows it added.
    source_sizes : {"intrinsic", "none"}
        Required, with no default, on a catalogue with size columns (registry
        ``sizes``: TGSS, SUMSS, NVSS, VLASS, LoTSS) and refused on any other:
        ``intrinsic`` loads each row's beam-deconvolved Gaussian FWHM axes and
        position angle, ``none`` every row as a point. See
        :mod:`radiosim.core.sky.loaders.vizier.sizes`.
    linear_polarization : {"catalogue", "none"}
        Required, with no default, on a catalogue that publishes its linear
        polarization (registry ``polarization``: NVSS) and refused on any
        other: ``catalogue`` loads each row's Stokes Q and U, ``none`` every
        row unpolarized. See
        :mod:`radiosim.core.sky.loaders.vizier.polarization`.
    size_upper_limits : {"zero", "half", "limit"}
        Required under ``source_sizes="intrinsic"`` on NVSS, whose axes may be
        upper limits: such an axis loads as 0, half the limit or the limit.
    limit_sizes_with_angle : {"point", "ellipse"}
        Required under ``size_upper_limits`` ``"half"`` or ``"limit"``: a row
        whose axes are both upper limits but which has a position angle loads
        as a point, or as the ellipse of its scaled limits at that angle.
    resolved_test : {"size_errors", "flux_ratio"}
        Required under ``source_sizes="intrinsic"`` on TGSS, whose fitted
        axes include the 25 arcsec beam: how a row is judged resolved (and its
        deconvolved axes loaded) or unresolved (a point).
    resolved_error_multiple : float
        Required under ``resolved_test="size_errors"``: a row is resolved when
        its fitted major axis exceeds the beam by more than this many times
        its error.

    Returns
    -------
    SkyModel
        Sky model with loaded point sources.

    Raises
    ------
    ValueError
        If ``catalog_key`` is not in ``VIZIER_POINT_CATALOGS``,
        ``flux_limit`` is not finite or ``max_rows`` is not positive.
    """
    if catalog_key not in VIZIER_POINT_CATALOGS:
        raise ValueError(
            f"Unknown VizieR catalog key '{catalog_key}'. "
            f"Available: {sorted(VIZIER_POINT_CATALOGS.keys())}"
        )

    if flux_limit is not None and not math.isfinite(flux_limit):
        raise ValueError(
            f"flux_limit must be a finite number of Jy, got {flux_limit!r}."
        )
    vizier_host = validate_vizier_host(vizier_host)
    info = VIZIER_POINT_CATALOGS[catalog_key]
    flux = info.resolve_flux(flux_quantity)
    if flux_limit is None:
        raise ValueError(
            flux_limit_message(
                f"Catalog {info.vizier_id}", flux, info.resolve_freq_mhz(row_selection)
            )
        )
    settings: list[str] = [f"flux_quantity={flux_quantity} ({flux.column})"]
    frame = info.resolve_position_frame(position_frame)
    if position_frame is not None:
        settings.append(f"position_frame={frame}")
    reports: list[str] = []
    size_rule = resolve_size_rule(
        info.sizes,
        catalog=f"Catalog '{catalog_key}'",
        source_sizes=source_sizes,
        size_upper_limits=size_upper_limits,
        limit_sizes_with_angle=limit_sizes_with_angle,
        resolved_test=resolved_test,
        resolved_error_multiple=resolved_error_multiple,
    )
    if info.sizes is not None:
        settings.extend(
            ["source_sizes=none"] if size_rule is None else size_rule.settings()
        )
    polarization = resolve_linear_polarization(
        info.polarization,
        linear_polarization,
        catalog=f"Catalog '{catalog_key}'",
    )
    if info.polarization is not None:
        settings.append(f"linear_polarization={linear_polarization}")
    index_rule = resolve_index_rule(
        info.spectral_index,
        catalog=f"Catalog '{catalog_key}'",
        options={
            "spectral_index": spectral_index,
            "fixed_spectral_index": fixed_spectral_index,
            "missing_spectral_index": missing_spectral_index,
            "max_spectral_index_error": max_spectral_index_error,
            "min_signal_to_noise": min_signal_to_noise,
            "max_pointing_distance_arcmin": max_pointing_distance_arcmin,
        },
        with_errors=report_frequencies_hz is not None,
    )
    settings.extend(index_rule.settings())
    if load_duplicate_partners:
        if info.duplicate_partners is None:
            raise ValueError(
                f"Catalog '{catalog_key}': load_duplicate_partners applies only "
                "to a catalogue that marks the preferred entry of a duplicated "
                "component (VLASS)"
            )
        settings.append("load_duplicate_partners=true")
    row_rules = info.resolve_row_rules(row_selection)
    resolved_selection = info.resolve_selection_name(row_selection)
    # The flux limit, the model reference frequency and the provenance band
    # are at the selected rows' nominal frequency; each row's ``ref_freq``
    # comes from ``info.freq_col`` when the catalog has one.
    freq_mhz = info.resolve_freq_mhz(row_selection)
    repeats = _with_coverage_noise_ratio(
        catalog_key, info.resolve_repeat_detections(row_selection), coverage_noise_ratio
    )
    if repeats is not None and repeats.claim_noise_ratio is not None:
        settings.append(f"coverage_noise_ratio={repeats.claim_noise_ratio:g}")
    pointing_messages = pointing_option_messages(
        info,
        {
            "flagged_pointings": flagged_pointings,
            "max_pointing_noise_ujy": max_pointing_noise_ujy,
            "winner_noise_ratio": winner_noise_ratio,
        },
    )
    if pointing_messages:
        raise ValueError(f"Catalog '{catalog_key}': " + "; ".join(pointing_messages))
    repeats = _with_winner_noise_ratio(catalog_key, repeats, winner_noise_ratio)
    if repeats is not None and repeats.winner_noise_ratio is not None:
        settings.append(f"winner_noise_ratio={repeats.winner_noise_ratio:g}")
    if info.flagged_images:
        settings.append(f"flagged_pointings={flagged_pointings}")
    if max_pointing_noise_ujy is not None:
        settings.append(f"max_pointing_noise_ujy={max_pointing_noise_ujy:g}")
    dropped_images, flagged_images = _pointing_exclusions(
        info=info,
        selection=resolved_selection,
        repeats=repeats,
        flagged_pointings=flagged_pointings,
        max_pointing_noise_ujy=max_pointing_noise_ujy,
    )
    outer = info.outer_flux_report
    catalog = _fetch_vizier_catalog(
        catalog_key=catalog_key,
        info=info,
        flux=flux,
        flux_limit=flux_limit,
        region=region,
        max_rows=max_rows,
        allow_full_catalog=allow_full_catalog,
        row_rules=row_rules,
        repeats=repeats,
        vizier_host=vizier_host,
        extra_columns=(
            *(() if outer is None else (outer.column,)),
            *(() if polarization is None else polarization.columns),
        ),
        size_columns=() if size_rule is None else size_rule.columns,
        index_columns=index_rule.columns,
    )
    if catalog is None and not load_duplicate_partners:
        selection_report = _selection_report(
            catalog_key=catalog_key,
            info=info,
            flux=flux,
            flux_limit=flux_limit,
            region=region,
            max_rows=max_rows,
            allow_full_catalog=allow_full_catalog,
            selection=resolved_selection,
            vizier_host=vizier_host,
            freq_mhz=freq_mhz,
            position_frame=frame,
            selected=_empty_vizier_sources(),
        )
        if selection_report is not None:
            reports.append(selection_report)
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
            vizier_host=vizier_host,
            settings=tuple(settings),
            reports=tuple(reports),
        )
    row_limit_note = None if catalog is None else _row_limit_note(catalog)
    if row_limit_note is not None:
        logger.warning(f"Catalog '{catalog_key}': {row_limit_note}.")
    sources = (
        _empty_vizier_sources()
        if catalog is None
        else _extract_vizier_sources(
            catalog_key=catalog_key,
            info=info,
            catalog=catalog,
            flux=flux,
            flux_limit=flux_limit,
            freq_mhz=freq_mhz,
            row_rules=row_rules,
            repeats=repeats,
            outer_column=None if outer is None else outer.column,
            sizes=size_rule,
            index_rule=index_rule,
            position_frame=frame,
            polarization=polarization,
        )
    )
    selection_report = _selection_report(
        catalog_key=catalog_key,
        info=info,
        flux=flux,
        flux_limit=flux_limit,
        region=region,
        max_rows=max_rows,
        allow_full_catalog=allow_full_catalog,
        selection=resolved_selection,
        vizier_host=vizier_host,
        freq_mhz=freq_mhz,
        position_frame=frame,
        selected=_apply_region_and_dedup(sources=sources, region=region),
    )
    if selection_report is not None:
        reports.append(selection_report)
    if load_duplicate_partners and info.duplicate_partners is not None:
        sources, partner_report = _with_duplicate_partners(
            catalog_key=catalog_key,
            info=info,
            rule=info.duplicate_partners,
            flux=flux,
            flux_limit=flux_limit,
            freq_mhz=freq_mhz,
            region=region,
            max_rows=max_rows,
            allow_full_catalog=allow_full_catalog,
            selection=resolved_selection,
            vizier_host=vizier_host,
            position_frame=frame,
            sources=sources,
            sizes=size_rule,
            index_rule=index_rule,
        )
        reports.append(partner_report)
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
    sources, excluded = _without_images(sources, dropped_images)
    n_passed = sources.n_sources
    sources, n_noise_decided = _keep_one_detection(
        catalog_key=catalog_key,
        repeats=_without_image_centres(repeats, dropped_images),
        sources=sources,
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
            row_limit_note=row_limit_note,
            vizier_host=vizier_host,
            settings=tuple(settings),
            reports=tuple(reports),
        )

    if outer is not None:
        reports.append(_outer_flux_report(catalog_key, outer, sources))
    if info.flagged_images or (
        repeats is not None and repeats.winner_noise_ratio is not None
    ):
        pointing_report = _pointing_report(
            repeats=repeats,
            flagged=flagged_images,
            flagged_pointings=flagged_pointings,
            max_pointing_noise_ujy=max_pointing_noise_ujy,
            excluded=excluded,
            sources=sources,
            n_noise_decided=n_noise_decided,
        )
        reports.append(pointing_report)
        logger.info(f"Catalog '{catalog_key}': {pointing_report}.")

    fallback_rows = sources.extras.get("flux_fallback")
    if fallback_rows is not None and flux.fallback_column is not None:
        n_fallback = int(np.count_nonzero(fallback_rows))
        report = (
            f"{n_fallback:,} of {sources.n_sources:,} rows' integrated flux from "
            f"{flux.fallback_column} ({flux.column} blank)"
        )
        reports.append(report)
        if n_fallback:
            logger.warning(
                f"Catalog '{catalog_key}': {report}; the two columns are "
                "different normalisations of the integrated flux."
            )

    logger.info(
        f"{catalog_key.upper()} loaded: {sources.n_sources:,} sources "
        f"(flux >= {flux_limit} Jy)"
    )

    major_arcsec = sources.major_arcsec
    minor_arcsec = sources.minor_arcsec
    pa_deg = sources.pa_deg
    if size_rule is not None:
        if major_arcsec is None or minor_arcsec is None or pa_deg is None:
            raise RuntimeError(f"Catalog '{catalog_key}': the sizes were not read")
        major_arcsec, minor_arcsec, pa_deg, size_report = finish_sizes(
            size_rule,
            catalog=f"Catalog '{catalog_key}'",
            dec_deg=np.rad2deg(sources.dec_rad),
            major=major_arcsec,
            minor=minor_arcsec,
            pa=pa_deg,
            case=sources.extras["size_case"],
            limit_major=sources.extras["size_limit_major"],
            limit_minor=sources.extras["size_limit_minor"],
        )
        reports.append(size_report)
        logger.info(f"Catalog '{catalog_key}': {size_report}.")

    stokes_q = stokes_u = None
    if polarization is not None:
        stokes_q, stokes_u = sources.extras["stokes_q"], sources.extras["stokes_u"]
        polarized_report = polarization_report(
            polarization,
            case=sources.extras["polarization_case"],
            stokes_i=sources.flux_jy,
            stokes_q=stokes_q,
            stokes_u=stokes_u,
            freq_mhz=freq_mhz,
        )
        reports.append(polarized_report)
        logger.info(f"Catalog '{catalog_key}': {polarized_report}.")

    spectral_report = index_report(
        index_rule,
        alpha=sources.spectral_index,
        code=sources.extras["index_code"],
        sigma=sources.extras["index_error"],
        flux_jy=sources.flux_jy,
        ref_freq_hz=sources.ref_freq_hz,
        report_frequencies_hz=report_frequencies_hz,
    )
    reports.append(spectral_report)
    logger.info(f"Catalog '{catalog_key}': {spectral_report}.")

    sky = create_from_arrays(
        ra_rad=sources.ra_rad,
        dec_rad=sources.dec_rad,
        flux=sources.flux_jy,
        spectral_index=sources.spectral_index,
        stokes_q=stokes_q,
        stokes_u=stokes_u,
        ref_freq=sources.ref_freq_hz,
        major_arcsec=major_arcsec,
        minor_arcsec=minor_arcsec,
        pa_deg=pa_deg,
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
        row_limit_note=row_limit_note,
        host=vizier_host,
        settings=tuple(settings),
        reports=tuple(reports),
    )
    return sky.replace(provenance=provenance)


# =========================================================================
# Public loader functions (registered)
# =========================================================================
