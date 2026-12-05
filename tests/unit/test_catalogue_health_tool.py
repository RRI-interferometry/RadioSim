"""Offline tests of ``tools/check_catalogue_health.py``.

The script queries VizieR and CASDA; these tests never do. They feed it
answers recorded from the live services on 2026-12-05 (UTC), trimmed to the
parts the script reads, and edited copies of them, and check the drift it
reports against what the answers say, read by eye.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_catalogue_health.py"


def _load_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_catalogue_health", _TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before running it: dataclasses look the module up by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


health: Any = _load_tool()

# vizier.cfa.harvard.edu, ``-source=VIII/62/wenss -out.max=1 -out.all``,
# 2026-12-05 13:40:35 UTC: the FIELDs of the one table, in served order, with
# the descriptions, INFOs and the one row's other cells dropped.
_WENSS_FIELDS = (
    ("recno", "int"),
    ("Name", "char"),
    ("f_Name", "char"),
    ("RA1950", "char"),
    ("DE1950", "char"),
    ("RAJ2000", "char"),
    ("DEJ2000", "char"),
    ("flg1", "char"),
    ("flg2", "char"),
    ("Speak", "int"),
    ("Sint", "int"),
    ("MajAxis", "short"),
    ("MinAxis", "short"),
    ("PA", "short"),
    ("Nse", "float"),
    ("Frame", "char"),
)


def _vizier_answer(fields: Sequence[tuple[str, str]], table: str) -> bytes:
    rows = "\n".join(
        f'    <FIELD name="{name}" datatype="{datatype}"/>' for name, datatype in fields
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
<INFO name="server_software" value="VizieR/7.6.1"/>
<RESOURCE ID="yCat_8062" name="VIII/62" type="results">
  <TABLE ID="VIII_62_wenss" name="{table}">
{rows}
<DATA><TABLEDATA>
<TR><TD>1</TD></TR>
</TABLEDATA></DATA>
  </TABLE>
</RESOURCE>
</VOTABLE>
""".encode()


WENSS_ANSWER = _vizier_answer(_WENSS_FIELDS, "VIII/62/wenss")

# vizier.cfa.harvard.edu, ``-source=VIII/nonexistent/xx``, 2026-12-05
# 13:40:36 UTC, trimmed to its first notices and the empty RESOURCE.
MISSING_TABLE_ANSWER = b"""<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
<INFO ID="Error" name="Error" value="Table or Catalog not found: VIII/nonexistent/xx"/>
<INFO name="Warning" value="can't find table or catalogue: VIII/nonexistent/xx"/>
<INFO name="Error" value=" --POSTGRES MSG db=0"/>
<INFO name="QUERY_STATUS" value="ERROR">
 --POSTGRES MSG db=0
</INFO>
<RESOURCE>
</RESOURCE>
</VOTABLE>
"""

_RACS_CUT = "AS110.racs_dr1_gaussians_galacticcut_v2021_08_v02"

# casda.csiro.au TAP sync, ``SELECT table_name, column_name, datatype FROM
# tap_schema.columns WHERE table_name IN (<the cut gaussians table>) AND
# column_name IN (...)``, 2026-12-05 UTC; the INFOs other than QUERY_STATUS
# dropped.
CASDA_ANSWER = f"""<?xml version="1.0" encoding="utf-8"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
<RESOURCE name="CASDA TAP Result" type='results'>
<INFO name="QUERY_STATUS" value="OK">Successful query</INFO>
<TABLE name="results">
<FIELD name="table_name" ID="table_name" datatype="char" arraysize="70" >
</FIELD>
<FIELD name="column_name" ID="column_name" datatype="char" arraysize="64" >
</FIELD>
<FIELD name="datatype" ID="datatype" datatype="char" arraysize="16" >
</FIELD>
<DATA>
<TABLEDATA>
<TR><TD>{_RACS_CUT}</TD><TD>dec</TD><TD>DOUBLE</TD></TR>
<TR><TD>{_RACS_CUT}</TD><TD>peak_flux</TD><TD>DOUBLE</TD></TR>
<TR><TD>{_RACS_CUT}</TD><TD>ra</TD><TD>DOUBLE</TD></TR>
<TR><TD>{_RACS_CUT}</TD><TD>total_flux_gaussian</TD><TD>DOUBLE</TD></TR>
<TR><TD>{_RACS_CUT}</TD><TD>total_flux_source</TD><TD>DOUBLE</TD></TR>
</TABLEDATA>
</DATA>
</TABLE>
</RESOURCE>
</VOTABLE>
""".encode()

# casda.csiro.au TAP sync, ``SELECT nosuch FROM tap_schema.columns``,
# 2026-12-05 UTC, whole answer.
CASDA_ERROR_ANSWER = b"""<?xml version="1.0"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
<RESOURCE name="CASDA TAP Result" type='results'>
<INFO name="QUERY_STATUS" value="ERROR">Unable to interpret query &apos;Unknown column &quot;nosuch&quot; ! [l.1 c.8 - l.1 c.14]&apos;</INFO>
</RESOURCE>
</VOTABLE>
"""


def _registry_expectation(entry: str) -> Any:
    (found,) = [e for e in health.registry_expectations() if e.entry == entry]
    return found


def _kinds(expectation: Any) -> dict[str, str]:
    return {c.column: c.kind for c in expectation.columns}


# --------------------------------------------------------------------------
# Reading the recorded answers
# --------------------------------------------------------------------------


def test_vizier_answer_gives_every_served_column_and_its_datatype() -> None:
    served = health.parse_vizier_answer(200, WENSS_ANSWER, "VIII/62/wenss")
    assert served.error is None
    assert dict(served.columns) == dict(_WENSS_FIELDS)


def test_vizier_answer_without_the_table_is_a_missing_table() -> None:
    served = health.parse_vizier_answer(
        200, MISSING_TABLE_ANSWER, "VIII/nonexistent/xx"
    )
    assert served.error is None
    assert served.columns is None
    assert served.messages[0] == "Table or Catalog not found: VIII/nonexistent/xx"


def test_vizier_answer_naming_another_table_is_a_missing_table() -> None:
    served = health.parse_vizier_answer(200, WENSS_ANSWER, "VIII/62/other")
    assert served.columns is None and served.error is None


@pytest.mark.parametrize(
    ("status", "content"),
    [
        (503, WENSS_ANSWER),
        (200, b"<html><body>Service unavailable</body></html>"),
        (200, b"not xml at all"),
    ],
)
def test_vizier_failure_is_an_error_not_drift(status: int, content: bytes) -> None:
    served = health.parse_vizier_answer(status, content, "VIII/62/wenss")
    assert served.columns is None
    assert served.error is not None


def test_tap_answer_gives_columns_and_a_table_with_no_row_is_missing() -> None:
    absent = "AS110.racs_dr1_sources_v2021_08_v01"
    served = health.parse_tap_columns(CASDA_ANSWER, [_RACS_CUT, absent])
    assert dict(served[_RACS_CUT].columns) == {
        "dec": "DOUBLE",
        "peak_flux": "DOUBLE",
        "ra": "DOUBLE",
        "total_flux_gaussian": "DOUBLE",
        "total_flux_source": "DOUBLE",
    }
    assert served[absent].columns is None and served[absent].error is None


def test_tap_error_answer_is_an_error_for_every_table() -> None:
    served = health.parse_tap_columns(CASDA_ERROR_ANSWER, [_RACS_CUT, "x.y"])
    for answer in served.values():
        assert answer.columns is None
        assert "Unknown column" in answer.error


@pytest.mark.parametrize(
    ("datatype", "kind"),
    [
        ("int", "integer"),
        ("short", "integer"),
        ("unsignedByte", "integer"),
        ("BIGINT", "integer"),
        ("double", "float"),
        ("REAL", "float"),
        ("DOUBLE", "float"),
        ("char", "text"),
        ("VARCHAR", "text"),
        ("boolean", "other"),
        ("TIMESTAMP", "other"),
    ],
)
def test_served_datatype_classes(datatype: str, kind: str) -> None:
    assert health.served_class(datatype) == kind


# --------------------------------------------------------------------------
# What the registry says the loaders read
# --------------------------------------------------------------------------


def test_wenss_expectations_follow_the_loader() -> None:
    kinds = _kinds(_registry_expectation("wenss"))
    # Sint is the integer flux column (also the survey parts' key flux),
    # positions are declared sexagesimal, flg1 is a text exclusion rule and
    # Frame names the survey part.
    assert kinds == {
        "RAJ2000": "text",
        "DEJ2000": "text",
        "Sint": "integer",
        "Speak": "integer",
        "flg1": "text",
        "Frame": "text",
    }


def test_nested_rule_and_flag_columns_are_found() -> None:
    vlass = _kinds(_registry_expectation("vlass"))
    assert vlass["DupFlag"] == "integer"  # duplicate-partner flag
    assert vlass["SCode"] == "text"  # empty-island marker
    assert vlass["MainSample"] == "integer"  # a row selection's rule
    assert vlass["QualFlag"] == "integer"  # a row selection's partner rule
    nvss = _kinds(_registry_expectation("nvss"))
    assert nvss["l_MajAxis"] == "text"  # size upper-limit flag
    assert nvss["RAJ2000"] == "number or text"  # not declared sexagesimal
    mals = _kinds(_registry_expectation("mals_dr2"))
    assert mals["DistPtg"] == "number"  # screening distance and row rule
    assert mals["Pointing"] == "text"  # repeat detections' image name


def test_every_catalogue_table_is_expected() -> None:
    from radiosim.core.sky.registry import RACS_CATALOGS, VIZIER_POINT_CATALOGS

    tables = {(e.service, e.table) for e in health.registry_expectations()}
    for entry in VIZIER_POINT_CATALOGS.values():
        assert ("vizier", entry.vizier_table) in tables
    for entry in RACS_CATALOGS.values():
        for kind in entry.tables.values():
            for tap_table in kind.tap_tables:
                assert ("casda", tap_table) in tables


def test_registered_network_loaders_have_no_coverage_gap() -> None:
    from radiosim.core.sky.registry import loader_registry

    services = {
        d.name: d.network_services
        for d in loader_registry.definitions()
        if d.network_services
    }
    assert services, "the registry has network loaders"
    assert health.coverage_gaps(services, health.registry_expectations()) == []


def test_unknown_network_service_is_a_coverage_gap() -> None:
    gaps = health.coverage_gaps(
        {"nvss": ("vizier",), "new_survey": ("ned",)},
        health.registry_expectations(),
    )
    assert len(gaps) == 1 and "'ned'" in gaps[0] and "'new_survey'" in gaps[0]


def test_schema_service_with_no_table_is_a_coverage_gap() -> None:
    gaps = health.coverage_gaps({"racs": ("casda",)}, [])
    assert len(gaps) == 1 and "'casda'" in gaps[0]


def test_conflicting_column_types_raise() -> None:
    column = health.ColumnExpectation
    with pytest.raises(ValueError, match="needs integer"):
        health._merged(iter([column("X", "integer", "a"), column("X", "text", "b")]))
    merged = health._merged(
        iter([column("X", "number", "a"), column("X", "integer", "b")])
    )
    assert merged == (column("X", "integer", "b"),)


# --------------------------------------------------------------------------
# The drift comparison
# --------------------------------------------------------------------------


def _with(fields: Sequence[tuple[str, str]], **changes: str | None) -> bytes:
    """The recorded WENSS fields with ``name=datatype`` changed (``None``
    drops the field)."""
    edited: list[tuple[str, str]] = []
    for name, datatype in fields:
        served = changes.get(name, datatype)
        if served is not None:
            edited.append((name, served))
    return _vizier_answer(edited, "VIII/62/wenss")


def _compare_wenss(content: bytes) -> Any:
    served = health.parse_vizier_answer(200, content, "VIII/62/wenss")
    return health.compare(_registry_expectation("wenss"), served)


def test_recorded_wenss_answer_has_no_drift() -> None:
    report = _compare_wenss(WENSS_ANSWER)
    assert report.status == "ok" and report.drifts == ()


def test_integer_flux_served_as_float_is_a_type_change() -> None:
    report = _compare_wenss(_with(_WENSS_FIELDS, Sint="double"))
    assert [(d.kind, d.column) for d in report.drifts] == [("type changed", "Sint")]
    assert "recorded integer, served double (float)" in report.drifts[0].detail


def test_sexagesimal_position_served_as_numbers_is_a_type_change() -> None:
    report = _compare_wenss(_with(_WENSS_FIELDS, RAJ2000="double"))
    assert [(d.kind, d.column) for d in report.drifts] == [("type changed", "RAJ2000")]


def test_column_gone_is_a_missing_column() -> None:
    report = _compare_wenss(_with(_WENSS_FIELDS, Frame=None, flg1=None))
    assert {(d.kind, d.column) for d in report.drifts} == {
        ("column missing", "Frame"),
        ("column missing", "flg1"),
    }


def test_unread_column_changing_is_not_drift() -> None:
    report = _compare_wenss(_with(_WENSS_FIELDS, Nse="char", recno=None))
    assert report.drifts == ()


def test_table_gone_is_a_missing_table_with_the_service_message() -> None:
    served = health.parse_vizier_answer(200, MISSING_TABLE_ANSWER, "VIII/62/wenss")
    report = health.compare(_registry_expectation("wenss"), served)
    assert [d.kind for d in report.drifts] == ["table missing"]
    assert "Table or Catalog not found" in report.drifts[0].detail


def test_position_not_declared_sexagesimal_takes_text_or_numbers() -> None:
    expectation = _registry_expectation("nvss")
    columns = {c.column: "double" for c in expectation.columns}
    columns.update({"l_MajAxis": "char", "l_MinAxis": "char"})
    for served_ra in ("char", "double"):
        columns["RAJ2000"] = columns["DEJ2000"] = served_ra
        report = health.compare(expectation, health.ServedTable(columns))
        assert report.drifts == ()


def test_racs_against_recorded_tap_answer() -> None:
    (cut,) = [e for e in health.registry_expectations() if e.table == _RACS_CUT]
    served = health.parse_tap_columns(CASDA_ANSWER, [_RACS_CUT])[_RACS_CUT]
    assert health.compare(cut, served).drifts == ()
    edited = CASDA_ANSWER.replace(
        b"<TD>peak_flux</TD><TD>DOUBLE", b"<TD>peak_flux</TD><TD>INTEGER"
    )
    served = health.parse_tap_columns(edited, [_RACS_CUT])[_RACS_CUT]
    assert [(d.kind, d.column) for d in health.compare(cut, served).drifts] == [
        ("type changed", "peak_flux")
    ]


# --------------------------------------------------------------------------
# The whole run, with recorded answers in place of the network
# --------------------------------------------------------------------------


def _fetcher(answers: Mapping[str, Any]) -> Callable[[Sequence[str]], dict[str, Any]]:
    def fetch(tables: Sequence[str]) -> dict[str, Any]:
        return {t: answers[t] for t in tables}

    return fetch


def _wenss_run(answer: Any, gaps: Sequence[str] = ()) -> tuple[int, str]:
    reports = health.check(
        [_registry_expectation("wenss")],
        {"vizier": _fetcher({"VIII/62/wenss": answer})},
    )
    return health.exit_status(reports, gaps), health.format_report(reports, gaps)


def test_exit_status_and_report() -> None:
    ok = health.parse_vizier_answer(200, WENSS_ANSWER, "VIII/62/wenss")
    status, text = _wenss_run(ok)
    assert status == 0 and text.startswith("ok ")

    drift = health.parse_vizier_answer(
        200, _with(_WENSS_FIELDS, Sint="double"), "VIII/62/wenss"
    )
    status, text = _wenss_run(drift)
    assert status == 1 and "TYPE CHANGED: 'Sint'" in text

    error = health.ServedTable(None, error="VizieR answered HTTP 503")
    status, text = _wenss_run(error)
    assert status == 2 and "COULD NOT CHECK: VizieR answered HTTP 503" in text

    status, text = _wenss_run(ok, gaps=["loader 'x': network service 'ned' ..."])
    assert status == 2 and "GAP" in text


def test_drift_outranks_an_unchecked_table() -> None:
    drift = health.compare(
        _registry_expectation("wenss"),
        health.parse_vizier_answer(200, MISSING_TABLE_ANSWER, "VIII/62/wenss"),
    )
    error = health.TableReport(_registry_expectation("nvss"), (), "HTTP 503")
    assert health.exit_status([drift, error], []) == 1


def test_service_with_no_fetcher_is_not_checked() -> None:
    reports = health.check([_registry_expectation("wenss")], {})
    assert reports[0].status == "ERROR"
    assert health.exit_status(reports, []) == 2
