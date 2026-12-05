"""Check that the catalogue tables and columns the network loaders read still exist.

For every catalogue entry in the sky-loader registry metadata whose
``network_services`` names a service that serves catalogue tables (VizieR
point catalogues, RACS through CASDA TAP), this asks the live service for the
table's column list and compares it with what the loader reads:

- the table must exist under the exact name the registry records;
- every column the entry names (any ``*_col``, ``column`` or ``*_column``
  field, at any depth: flux, position, size, spectral-index, row-rule,
  repeat-detection and survey-part columns) must exist;
- each column must still be served with the type the loader code expects:
  an integer flux column (``CatalogFluxColumn.integer``, WENSS ``Sint``) as
  integers and every other flux column as floating point, text for
  positions declared sexagesimal (``coords_sexagesimal``) and numbers or
  text for other positions (the loader detects sexagesimal text), text for
  text row rules, flag columns and image names, integers for integer row
  rules, and a number of either kind elsewhere.

It also checks that every network service a registered loader declares is
covered: a service with no checker here, and not listed as a service that
serves data files rather than tables, is reported, so a new kind of network
loader cannot go unchecked without notice.

This script queries the network. It is not part of any test gate; run it by
hand (see ``docs/contributing.rst``, "Catalogue Health Check")::

    python tools/check_catalogue_health.py --vizier-host vizier.cfa.harvard.edu

Exit status: 0 when every table and column is as recorded; 1 when any drift
was found (table missing, column missing, type changed); 2 when there is no
drift but something could not be checked (a service error, or a network
service with no checker).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Any, cast
from xml.etree import ElementTree

from pydantic import BaseModel

from radiosim.core.sky.registry import (
    CASDA_TAP_URL,
    RACS_CATALOGS,
    VIZIER_POINT_CATALOGS,
    CatalogFluxColumn,
    CatalogSizes,
    DuplicatePartnerRule,
    RacsCatalogEntry,
    VizierCatalogEntry,
    VizierRepeatDetections,
    VizierRowRule,
    VizierSurveyParts,
    loader_registry,
)

# Type classes a column is expected to have. ``number`` accepts integer or
# floating point, ``number or text`` accepts those or text; the others accept
# exactly their own class.
INTEGER = "integer"
FLOAT = "float"
NUMBER = "number"
TEXT = "text"
NUMBER_OR_TEXT = "number or text"

#: The served type classes each expected class accepts.
ACCEPTS: dict[str, frozenset[str]] = {
    INTEGER: frozenset({INTEGER}),
    FLOAT: frozenset({FLOAT}),
    TEXT: frozenset({TEXT}),
    NUMBER: frozenset({INTEGER, FLOAT}),
    NUMBER_OR_TEXT: frozenset({INTEGER, FLOAT, TEXT}),
}

# Served datatypes, by type class. VizieR names VOTable datatypes (``int``,
# ``short``, ``double``, ``char``); CASDA's ``tap_schema.columns`` names ADQL
# types (``INTEGER``, ``DOUBLE``, ``VARCHAR``). Compared case-insensitively.
_SERVED_CLASSES: dict[str, frozenset[str]] = {
    INTEGER: frozenset(
        {
            "unsignedbyte",
            "short",
            "int",
            "long",
            "smallint",
            "integer",
            "bigint",
            "tinyint",
        }
    ),
    FLOAT: frozenset({"float", "double", "real", "double precision"}),
    TEXT: frozenset({"char", "unicodechar", "varchar", "clob", "string"}),
}

#: Network services that serve data files, not catalogue tables, so there is
#: no table or column to check. A service in neither this map nor
#: :data:`SCHEMA_SERVICES` is reported as not covered.
DATA_FILE_SERVICES: dict[str, str] = {
    "pygdsm_data": "downloads pygdsm's sky-model data files; no catalogue table",
    "pysm3_data": "downloads PySM3's template files; no catalogue table",
}

#: Network services whose catalogue tables this script checks.
SCHEMA_SERVICES: tuple[str, ...] = ("vizier", "casda")

# A registry field that names a catalogue column.
_COLUMN_FIELD = re.compile(r"(?:^|_)col(?:umn)?$")


@dataclass(frozen=True)
class ColumnExpectation:
    """One column a loader reads, the type class it expects, and the registry
    field that names it."""

    column: str
    kind: str
    field: str


@dataclass(frozen=True)
class TableExpectation:
    """One served table a catalogue entry reads, and the columns it reads."""

    service: str
    loader: str
    entry: str
    table: str
    columns: tuple[ColumnExpectation, ...]


@dataclass(frozen=True)
class ServedTable:
    """What a service says about one table.

    ``columns`` maps each served column to its datatype, or is ``None`` when
    the table does not exist; ``error`` is set (and ``columns`` is ``None``)
    when the service could not be asked or its answer could not be read.
    ``messages`` are what the service said about the table (error notices).
    """

    columns: Mapping[str, str] | None
    messages: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class Drift:
    """One difference between the registry and the served table."""

    kind: str  # "table missing", "column missing", "type changed"
    detail: str
    column: str | None = None


@dataclass(frozen=True)
class TableReport:
    """The outcome of checking one table."""

    expectation: TableExpectation
    drifts: tuple[Drift, ...]
    error: str | None = None

    @property
    def status(self) -> str:
        if self.drifts:
            return "DRIFT"
        if self.error is not None:
            return "ERROR"
        return "ok"


# --------------------------------------------------------------------------
# What the loaders read, from the registry metadata
# --------------------------------------------------------------------------


def _expected_kind(owner: BaseModel, field: str, entry: BaseModel) -> str:
    """The type class the loader code needs for ``owner.field``.

    Each case mirrors how the loader reads the column: the flux reader raises
    if an integer column is not served as integers or another flux column is
    (``CatalogFluxColumn.integer``); text columns go through the text reader;
    an integer row rule compares integers; every other column goes through
    the numeric reader, which takes integers or floating point.
    """
    if isinstance(owner, CatalogFluxColumn):
        return INTEGER if owner.integer else FLOAT
    if isinstance(owner, VizierRowRule):
        if owner.max_value is not None:
            return NUMBER
        if owner.exclude_value is not None:
            return TEXT
        if all(isinstance(value, int) for value in owner.keep_values):
            return INTEGER
        return TEXT
    if isinstance(owner, DuplicatePartnerRule):
        return INTEGER if field == "flag_column" else TEXT
    if isinstance(owner, VizierRepeatDetections) and field in {
        "image_col",
        "extended_col",
    }:
        return TEXT
    if isinstance(owner, VizierSurveyParts):
        return TEXT if field == "column" else INTEGER
    if isinstance(owner, CatalogSizes) and field in {
        "major_limit_col",
        "minor_limit_col",
    }:
        return TEXT
    if (
        owner is entry
        and isinstance(entry, VizierCatalogEntry)
        and field in {"ra_col", "dec_col"}
    ):
        # Declared sexagesimal: read as hour/degree text, so a column served as
        # numbers would be misread. Not declared: the loader reads degrees,
        # and detects sexagesimal text from the first row and reads it as such
        # (NVSS and SUMSS positions are served as text), so either is read.
        return TEXT if entry.coords_sexagesimal else NUMBER_OR_TEXT
    return NUMBER


def _walk_columns(
    model: BaseModel, path: str, entry: BaseModel
) -> Iterator[ColumnExpectation]:
    """Every column a registry model names, at any depth, with its type class."""
    for field in type(model).model_fields:
        value = getattr(model, field)
        where = f"{path}.{field}" if path else field
        if isinstance(value, str) and _COLUMN_FIELD.search(field):
            yield ColumnExpectation(value, _expected_kind(model, field, entry), where)
        else:
            yield from _walk_value(value, where, entry)


def _walk_value(
    value: object, path: str, entry: BaseModel
) -> Iterator[ColumnExpectation]:
    if isinstance(value, BaseModel):
        yield from _walk_columns(value, path, entry)
    elif isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        for key, item in mapping.items():
            yield from _walk_value(item, f"{path}[{key!r}]", entry)
    elif isinstance(value, (tuple, list)):
        items = cast("Sequence[object]", value)
        for index, item in enumerate(items):
            yield from _walk_value(item, f"{path}[{index}]", entry)


def _merged(expectations: Iterator[ColumnExpectation]) -> tuple[ColumnExpectation, ...]:
    """One expectation per column. A column named by several fields keeps
    the narrowest type class (a field that needs ``integer`` wins over one
    that takes any ``number``); two fields that need different specific
    classes are a registry inconsistency and raise."""
    merged: dict[str, ColumnExpectation] = {}
    for new in expectations:
        known = merged.get(new.column)
        if known is None or ACCEPTS[new.kind] < ACCEPTS[known.kind]:
            merged[new.column] = new
        elif not ACCEPTS[known.kind] <= ACCEPTS[new.kind]:
            raise ValueError(
                f"column {new.column!r}: {known.field} needs {known.kind} "
                f"but {new.field} needs {new.kind}"
            )
    return tuple(merged.values())


def vizier_expectations(
    catalogs: Mapping[str, VizierCatalogEntry],
) -> list[TableExpectation]:
    """The one table each VizieR catalogue entry reads, and its columns."""
    return [
        TableExpectation(
            service=entry.network_services[0],
            loader=entry.loader_name,
            entry=key,
            table=entry.vizier_table,
            columns=_merged(_walk_columns(entry, "", entry)),
        )
        for key, entry in catalogs.items()
    ]


def racs_expectations(
    catalogs: Mapping[str, RacsCatalogEntry],
) -> list[TableExpectation]:
    """Every CASDA TAP table each RACS band and table kind reads."""
    expectations: list[TableExpectation] = []
    for band, entry in catalogs.items():
        for kind, table in entry.tables.items():
            columns = _merged(_walk_columns(table, f"tables[{kind!r}]", entry))
            for tap_table in table.tap_tables:
                expectations.append(
                    TableExpectation(
                        service=entry.network_services[0],
                        loader=entry.loader_name,
                        entry=f"{band}/{kind}",
                        table=tap_table,
                        columns=columns,
                    )
                )
    return expectations


def registry_expectations() -> list[TableExpectation]:
    """Every served table the registry's catalogue entries read."""
    return [
        *vizier_expectations(VIZIER_POINT_CATALOGS),
        *racs_expectations(RACS_CATALOGS),
    ]


def coverage_gaps(
    loader_services: Mapping[str, Sequence[str]],
    expectations: Sequence[TableExpectation],
) -> list[str]:
    """What the check does not cover, one line each.

    ``loader_services`` maps each registered loader to the network services
    it declares. A service with no checker that is not a known data-file
    service is a gap; so is a checked service that loaders declare but on
    which no catalogue entry names a table. A loader with no entry of its own
    that reaches a service through other loaders (the ``realistic_foreground``
    recipe) is covered by those loaders' entries.
    """
    gaps: list[str] = []
    for loader, services in sorted(loader_services.items()):
        for service in services:
            if service in DATA_FILE_SERVICES:
                continue
            if service not in SCHEMA_SERVICES:
                gaps.append(
                    f"loader {loader!r}: network service {service!r} has no "
                    "checker in this script and is not a known data-file service"
                )
    checked = {e.service for e in expectations}
    for service in SCHEMA_SERVICES:
        users = [name for name, s in loader_services.items() if service in s]
        if users and service not in checked:
            gaps.append(
                f"network service {service!r} is declared by "
                f"{', '.join(sorted(users))} but no catalogue entry names a table on it"
            )
    return gaps


# --------------------------------------------------------------------------
# Comparison (pure; tested offline)
# --------------------------------------------------------------------------


def served_class(datatype: str) -> str:
    """The type class of a served datatype (``other`` when it is none)."""
    name = datatype.strip().lower()
    for kind, names in _SERVED_CLASSES.items():
        if name in names:
            return kind
    return "other"


def compare(expectation: TableExpectation, served: ServedTable) -> TableReport:
    """The drift between what ``expectation`` reads and the ``served`` table."""
    if served.error is not None:
        return TableReport(expectation, (), served.error)
    if served.columns is None:
        said = served.messages[0] if served.messages else ""
        detail = f"{expectation.service} has no table {expectation.table!r}"
        if said:
            detail += f" (the service said: {said})"
        return TableReport(expectation, (Drift("table missing", detail),))
    drifts: list[Drift] = []
    for column in expectation.columns:
        datatype = served.columns.get(column.column)
        if datatype is None:
            drifts.append(
                Drift(
                    "column missing",
                    f"{column.column!r} ({column.field}) is not served",
                    column.column,
                )
            )
            continue
        kind = served_class(datatype)
        if kind not in ACCEPTS[column.kind]:
            drifts.append(
                Drift(
                    "type changed",
                    f"{column.column!r} ({column.field}): recorded {column.kind}, "
                    f"served {datatype} ({kind})",
                    column.column,
                )
            )
    return TableReport(expectation, tuple(drifts))


# --------------------------------------------------------------------------
# Reading the services' answers (pure; tested offline with recorded answers)
# --------------------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_vizier_answer(status_code: int, content: bytes, table: str) -> ServedTable:
    """The columns VizieR serves in ``table``, from one ``-out.all`` answer.

    An answer that is not an HTTP 200 VOTable is an error (nothing is known
    about the table). A VOTable with no ``TABLE`` of exactly that name means
    the table does not exist; VizieR's ``Error`` notices come along as
    ``messages``.
    """
    if status_code != 200:
        return ServedTable(None, error=f"VizieR answered HTTP {status_code}")
    try:
        root = ElementTree.parse(BytesIO(content)).getroot()
    except ElementTree.ParseError as exc:
        return ServedTable(None, error=f"VizieR's answer is not XML ({exc})")
    if _local(root.tag) != "VOTABLE":
        return ServedTable(None, error="VizieR's answer is not a VOTable")
    messages = tuple(
        dict.fromkeys(
            value
            for element in root.iter()
            if _local(element.tag) == "INFO"
            and element.get("name", "").lower() == "error"
            and (value := element.get("value", "").strip())
        )
    )
    for element in root.iter():
        if _local(element.tag) == "TABLE" and element.get("name") == table:
            columns = {
                field.get("name", ""): field.get("datatype", "")
                for field in element
                if _local(field.tag) == "FIELD"
            }
            return ServedTable(columns, messages)
    return ServedTable(None, messages)


def parse_tap_columns(content: bytes, tables: Sequence[str]) -> dict[str, ServedTable]:
    """Each of ``tables``' served columns, from a TAP answer to
    ``SELECT table_name, column_name, datatype FROM tap_schema.columns``.

    A table with no row in the answer does not exist. An answer the service
    marks ``QUERY_STATUS="ERROR"`` (or that is not a VOTable) is an error for
    every table.
    """
    try:
        root = ElementTree.parse(BytesIO(content)).getroot()
    except ElementTree.ParseError as exc:
        return {
            t: ServedTable(None, error=f"TAP answer is not XML ({exc})") for t in tables
        }
    if _local(root.tag) != "VOTABLE":
        return {
            t: ServedTable(None, error="TAP answer is not a VOTable") for t in tables
        }
    for element in root.iter():
        if (
            _local(element.tag) == "INFO"
            and element.get("name") == "QUERY_STATUS"
            and element.get("value", "").upper() == "ERROR"
        ):
            said = (element.text or "").strip() or "(no message)"
            return {
                t: ServedTable(None, error=f"TAP query failed: {said}") for t in tables
            }
    names: list[str] = []
    rows: list[list[str]] = []
    for element in root.iter():
        tag = _local(element.tag)
        if tag == "FIELD":
            names.append(element.get("name", "").lower())
        elif tag == "TR":
            rows.append(
                [(td.text or "").strip() for td in element if _local(td.tag) == "TD"]
            )
        elif tag in {"BINARY", "BINARY2", "FITS"}:
            return {
                t: ServedTable(None, error=f"TAP answer is {tag}, not TABLEDATA")
                for t in tables
            }
    wanted = ("table_name", "column_name", "datatype")
    if any(name not in names for name in wanted):
        return {
            t: ServedTable(
                None, error=f"TAP answer has columns {names}, not {list(wanted)}"
            )
            for t in tables
        }
    at = [names.index(name) for name in wanted]
    served: dict[str, dict[str, str]] = {}
    for row in rows:
        table, column, datatype = (row[i] for i in at)
        served.setdefault(table, {})[column] = datatype
    return {t: ServedTable(served.get(t)) for t in tables}


# --------------------------------------------------------------------------
# Live fetchers (network; not exercised by the tests)
# --------------------------------------------------------------------------


def fetch_vizier(tables: Sequence[str], *, vizier_host: str) -> dict[str, ServedTable]:
    """Ask ``vizier_host`` for every column of each table (one row each)."""
    from radiosim.core.sky.loaders.vizier.core import Vizier
    from radiosim.utils.network import require_service
    from radiosim.utils.vizier_host import validate_vizier_host

    host = validate_vizier_host(vizier_host)
    try:
        require_service("vizier", "check catalogue health", host=host)
    except ConnectionError as exc:
        return {t: ServedTable(None, error=str(exc)) for t in tables}
    client: Any = Vizier(columns=["**"], row_limit=1, vizier_server=host)
    served: dict[str, ServedTable] = {}
    for table in tables:
        try:
            response = client.get_catalogs_async(table)
        except Exception as exc:
            served[table] = ServedTable(None, error=f"VizieR request failed: {exc}")
            continue
        served[table] = parse_vizier_answer(
            int(response.status_code), bytes(response.content), table
        )
    return served


def fetch_casda(tables: Sequence[str], *, timeout: float) -> dict[str, ServedTable]:
    """Ask CASDA's TAP schema for every column of each table (one query)."""
    import requests

    from radiosim.utils.network import require_service

    try:
        require_service("casda", "check catalogue health")
    except ConnectionError as exc:
        return {t: ServedTable(None, error=str(exc)) for t in tables}
    names = ", ".join("'" + t.replace("'", "''") + "'" for t in tables)
    query = (
        "SELECT table_name, column_name, datatype FROM tap_schema.columns "
        f"WHERE table_name IN ({names})"
    )
    try:
        response = requests.get(
            CASDA_TAP_URL.rstrip("/") + "/sync",
            params={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "votable",
                "QUERY": query,
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return {
            t: ServedTable(None, error=f"CASDA TAP request failed: {exc}")
            for t in tables
        }
    if response.status_code != 200:
        error = f"CASDA TAP answered HTTP {response.status_code}"
        return {t: ServedTable(None, error=error) for t in tables}
    return parse_tap_columns(response.content, tables)


# --------------------------------------------------------------------------
# Running and reporting
# --------------------------------------------------------------------------

Fetcher = Callable[[Sequence[str]], Mapping[str, ServedTable]]


def check(
    expectations: Sequence[TableExpectation], fetchers: Mapping[str, Fetcher]
) -> list[TableReport]:
    """Check every expectation, asking each service once for all its tables."""
    reports: list[TableReport] = []
    by_service: dict[str, list[TableExpectation]] = {}
    for expectation in expectations:
        by_service.setdefault(expectation.service, []).append(expectation)
    for service, group in by_service.items():
        fetch = fetchers.get(service)
        if fetch is None:
            reports.extend(
                TableReport(e, (), f"no checker for service {service!r}") for e in group
            )
            continue
        served = fetch(list(dict.fromkeys(e.table for e in group)))
        for expectation in group:
            answer = served.get(expectation.table)
            if answer is None:
                answer = ServedTable(None, error="the fetcher returned nothing")
            reports.append(compare(expectation, answer))
    return reports


def format_report(reports: Sequence[TableReport], gaps: Sequence[str]) -> str:
    """A plain-text report: one line per table, a line per drift, a summary."""
    lines: list[str] = []
    for report in reports:
        e = report.expectation
        where = f"{e.loader}:{e.entry}"
        head = f"{report.status:<5}  {e.service:<6}  {where:<24}  {e.table}"
        if report.status == "ok":
            lines.append(f"{head}  ({len(e.columns)} columns)")
            continue
        lines.append(head)
        for drift in report.drifts:
            lines.append(f"         {drift.kind.upper()}: {drift.detail}")
        if report.error is not None:
            lines.append(f"         COULD NOT CHECK: {report.error}")
    for gap in gaps:
        lines.append(f"GAP    {gap}")
    n_drift = sum(1 for r in reports if r.status == "DRIFT")
    n_error = sum(1 for r in reports if r.status == "ERROR")
    n_ok = sum(1 for r in reports if r.status == "ok")
    lines.append(
        f"\n{len(reports)} table(s): {n_ok} ok, {n_drift} with drift, "
        f"{n_error} not checked; {len(gaps)} coverage gap(s)"
    )
    return "\n".join(lines)


def exit_status(reports: Sequence[TableReport], gaps: Sequence[str]) -> int:
    """0 all as recorded; 1 any drift; 2 no drift but something unchecked."""
    if any(r.drifts for r in reports):
        return 1
    if gaps or any(r.error is not None for r in reports):
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check that the catalogue tables and columns RadioSim's network "
            "loaders read still exist with the recorded types (network)."
        )
    )
    _ = parser.add_argument(
        "--vizier-host",
        required=True,
        help="VizieR server to ask, e.g. vizier.cfa.harvard.edu (no default)",
    )
    _ = parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="CASDA TAP request timeout in seconds",
    )
    args = parser.parse_args(argv)

    expectations = registry_expectations()
    loader_services = {
        definition.name: definition.network_services
        for definition in loader_registry.definitions()
        if definition.network_services
    }
    gaps = coverage_gaps(loader_services, expectations)
    fetchers: dict[str, Fetcher] = {
        "vizier": lambda tables: fetch_vizier(tables, vizier_host=args.vizier_host),
        "casda": lambda tables: fetch_casda(tables, timeout=args.timeout),
    }
    reports = check(expectations, fetchers)
    print(format_report(reports, gaps))
    return exit_status(reports, gaps)


if __name__ == "__main__":
    sys.exit(main())
