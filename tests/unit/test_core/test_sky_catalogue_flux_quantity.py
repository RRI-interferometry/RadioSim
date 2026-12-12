"""Which flux density a catalogue load reads: ``flux_quantity`` (queue rows 76, 138).

Every catalogue load names ``integrated`` or ``peak``, with no default; a
quantity the catalogue does not publish is refused, and GLEAM's integrated
flux is the fitted 200 MHz flux where the fit exists and the wideband
``Fintwide`` elsewhere, with the fallback rows counted. RACS reads CASDA's
``AS110.`` tables, sources or components as stated (row 138).

The model server below answers a query with the rows of its table that pass
every column constraint it was sent, reading ``>=X`` as a numeric cut on that
column and dropping a blank value, as VizieR does.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders.vizier import core as vizier_core
from radiosim.core.sky.loaders.vizier import racs as racs_module
from radiosim.core.sky.registry import (
    RACS_CATALOGS,
    VIZIER_POINT_CATALOGS,
    loader_registry,
)
from radiosim.io.config import parse_sky_source_config

VIZIER_HOST = "vizier.example.invalid"
PRECISION = PrecisionConfig.double()


class _ModelServer:
    """A VizieR stand-in that cuts its table by the constraints it is sent."""

    table: Table
    queries: list[dict[str, str]] = []

    def __init__(self, columns, row_limit, vizier_server=None):
        self.column_filters: dict[str, str] = {}
        self.truncated = False

    def _answer(self) -> list[Table]:
        type(self).queries.append(dict(self.column_filters))
        keep = np.ones(len(self.table), dtype=bool)
        for column, constraint in self.column_filters.items():
            match = re.fullmatch(r">=(-?[0-9.]+)", constraint)
            assert match, constraint
            values = self.table[column]
            filled = np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)
            keep &= np.isfinite(filled) & (filled >= float(match.group(1)))
        rows = self.table[keep]
        rows.meta["name"] = self.table.meta["name"]
        return [rows] if len(rows) else []

    def get_catalogs(self, catalog):
        return self._answer()

    def query_region(self, center, **kwargs):
        return self._answer()


@pytest.fixture
def model_server(monkeypatch):
    def install(table: Table) -> type[_ModelServer]:
        _ModelServer.table = table
        _ModelServer.queries = []
        monkeypatch.setattr(vizier_core, "Vizier", _ModelServer)
        monkeypatch.setattr(vizier_core, "require_service", lambda *_a, **_k: None)
        return _ModelServer

    return install


def _gleam_table() -> Table:
    """Four GLEAM EGC rows: two with a fitted 200 MHz flux, two without (their
    Fintwide is the wideband image's integrated flux)."""
    table = Table(
        {
            "RAJ2000": [10.0, 11.0, 12.0, 13.0],
            "DEJ2000": [-30.0, -30.0, -30.0, -30.0],
            "Fpwide": [0.9, 1.9, 2.9, 0.4],
            "Fintwide": [1.1, 2.1, 3.1, 0.6],
            "Fintfit200": MaskedColumn(
                [1.0, 2.0, 0.0, 0.0], mask=[False, False, True, True]
            ),
            "alpha": MaskedColumn(
                [-0.7, -0.8, 0.0, 0.0], mask=[False, False, True, True]
            ),
            "e_alpha": MaskedColumn(
                [0.05, 0.06, 0.0, 0.0], mask=[False, False, True, True]
            ),
        }
    )
    table.meta["name"] = "VIII/100/gleamegc"
    return table


def _load_gleam(flux_quantity: str | None, flux_limit: float = 0.5):
    return vizier_core._load_from_vizier_catalog(
        "gleam_egc",
        flux_limit,
        precision=PRECISION,
        vizier_host=VIZIER_HOST,
        allow_full_catalog=True,
        flux_quantity=flux_quantity,
        position_frame="icrs",
        spectral_index="catalogue",
        missing_spectral_index=-0.8,
    )


# ---------------------------------------------------------------------------
# Required, refused where the catalogue does not publish it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(VIZIER_POINT_CATALOGS))
def test_a_vizier_load_without_flux_quantity_is_refused_before_any_request(
    key, monkeypatch
):
    """The parent loaded its one registry column; now the load names it."""

    def no_fetch(**_kwargs: Any) -> None:
        raise AssertionError("a request was made")

    monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", no_fetch)
    with pytest.raises(ValueError, match="flux_quantity is required, with no default"):
        vizier_core._load_from_vizier_catalog(
            key,
            0.1,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            allow_full_catalog=True,
        )


@pytest.mark.parametrize(
    ("key", "missing", "offered"),
    [
        ("vlssr", "integrated", "Sp"),
        ("nvss", "peak", "S1.4"),
        ("3c", "peak", "S178MHz"),
    ],
)
def test_a_quantity_the_catalogue_does_not_publish_is_refused(key, missing, offered):
    """VLSSr lists a peak brightness only, NVSS and 3CR an integrated flux only
    (VizieR column descriptions)."""
    with pytest.raises(ValueError, match=f"no {missing} flux column.*{offered}"):
        vizier_core._load_from_vizier_catalog(
            key,
            0.1,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            allow_full_catalog=True,
            flux_quantity=missing,
        )


def test_gleam_peak_column_is_per_beam():
    """``Fpwide`` is a peak flux in Jy/beam (VizieR), labelled 'Jy' before."""
    for key in ("gleam_egc", "gleam_x_dr1", "gleam_x_dr2", "gleam_gal"):
        peak = VIZIER_POINT_CATALOGS[key].resolve_flux("peak")
        assert (peak.column, peak.unit) == ("Fpwide", "Jy/beam")


@pytest.mark.parametrize(
    ("key", "integrated"),
    [
        ("gleam_egc", "Fintfit200"),
        ("gleam_gal", "Fintfit200"),
        ("gleam_x_dr1", "Fintfit200-SP"),
        ("gleam_x_dr2", "Fintfit200-SP"),
    ],
)
def test_gleam_integrated_is_the_fitted_flux_with_fintwide_as_fallback(key, integrated):
    """VIII/100 and VIII/102 publish Fintfit200, VIII/110 and VIII/113 the
    power-law Fintfit200-SP; all four publish Fintwide (CfA, 2026-12-03)."""
    flux = VIZIER_POINT_CATALOGS[key].resolve_flux("integrated")
    assert (flux.column, flux.fallback_column, flux.unit) == (
        integrated,
        "Fintwide",
        "Jy",
    )


def test_yaml_catalogue_sources_require_flux_quantity():
    """A typed and an option-style source both name the missing setting."""
    with pytest.raises(ValueError, match="flux_quantity"):
        parse_sky_source_config({"kind": "gleam", "vizier_host": VIZIER_HOST})
    with pytest.raises(ValueError, match="flux_quantity is required"):
        parse_sky_source_config(
            {"kind": "nvss", "options": {"vizier_host": VIZIER_HOST}}
        )
    config = parse_sky_source_config(
        {
            "kind": "nvss",
            "options": {
                "vizier_host": VIZIER_HOST,
                "linear_polarization": "none",
                "flux_quantity": "integrated",
                "position_frame": "icrs",
                "flux_limit": 0.01,
                "source_sizes": "none",
                "spectral_index": "fixed",
                "fixed_spectral_index": -0.7,
            },
        }
    )
    _name, kwargs = config.to_loader_request()
    assert kwargs["flux_quantity"] == "integrated"


# ---------------------------------------------------------------------------
# The selected column is the one cut and loaded
# ---------------------------------------------------------------------------


def test_peak_and_integrated_load_their_own_columns(model_server):
    """TGSS: ``Speak`` and ``Stotal`` differ per row; each quantity loads and
    cuts its own column (the parent loaded Stotal only)."""
    table = Table(
        {
            "RAJ2000": [10.0, 11.0],
            "DEJ2000": [-30.0, -31.0],
            "Stotal": [300.0, 80.0],
            "Speak": [120.0, 70.0],
        }
    )
    table.meta["name"] = "J/A+A/598/A78/table3"
    server = model_server(table)
    loads = {}
    for quantity in ("integrated", "peak"):
        loads[quantity] = vizier_core._load_from_vizier_catalog(
            "tgss",
            0.1,
            precision=PRECISION,
            vizier_host=VIZIER_HOST,
            allow_full_catalog=True,
            flux_quantity=quantity,
            position_frame="icrs",
            source_sizes="none",
            spectral_index="fixed",
            fixed_spectral_index=-0.7,
        )
    assert np.asarray(loads["integrated"].point.flux).tolist() == [0.3]
    assert np.asarray(loads["peak"].point.flux).tolist() == [0.12]
    assert [set(q) for q in server.queries] == [{"Stotal"}, {"Speak"}]
    assert "flux_quantity=peak (Speak)" in loads["peak"].provenance.notes


def test_gleam_integrated_falls_back_to_fintwide_and_reports_it(model_server, caplog):
    """Rows with a fitted flux load it; rows without load Fintwide. A second
    query is cut on Fintwide, and of its rows only those with a blank
    Fintfit200 are used, so no row loads twice."""
    server = model_server(_gleam_table())
    sky = _load_gleam("integrated")
    assert np.asarray(sky.point.flux).tolist() == [1.0, 2.0, 3.1, 0.6]
    assert [set(q) for q in server.queries] == [{"Fintfit200"}, {"Fintwide"}]
    notes = sky.provenance.notes
    assert "flux_quantity=integrated (Fintfit200)" in notes
    assert "2 of 4 rows' integrated flux from Fintwide (Fintfit200 blank)" in notes
    assert any("Fintwide" in r.getMessage() for r in caplog.records)


def test_gleam_fallback_rows_obey_the_flux_limit(model_server):
    """At 1.05 Jy the fallback row of 0.6 Jy Fintwide is cut, the 3.1 Jy one
    loads, and the row whose fitted flux (1.0 Jy) is below the limit does not
    come back through its larger Fintwide (1.1 Jy)."""
    model_server(_gleam_table())
    sky = _load_gleam("integrated", flux_limit=1.05)
    assert np.asarray(sky.point.flux).tolist() == [2.0, 3.1]


def test_gleam_peak_reads_fpwide(model_server):
    model_server(_gleam_table())
    sky = _load_gleam("peak")
    assert np.asarray(sky.point.flux).tolist() == [0.9, 1.9, 2.9]


# ---------------------------------------------------------------------------
# RACS on CASDA's AS110 tables (row 138)
# ---------------------------------------------------------------------------


class _RecordingTap:
    queries: list[str] = []

    def __init__(self, url: str) -> None:
        self.url = url

    def launch_job(self, adql: str) -> Any:
        type(self).queries.append(adql)

        class _Job:
            def get_results(self) -> Table:
                table = re.search(r"FROM (\S+)", adql).group(1)
                flux_col = re.search(r"WHERE (\w+) >=", adql).group(1)
                return Table(
                    {
                        "ra": [150.0],
                        "dec": [-30.0],
                        flux_col: [400.0 if "galacticregion" in table else 300.0],
                    }
                )

        return _Job()


@pytest.fixture
def recording_tap(monkeypatch):
    _RecordingTap.queries = []
    monkeypatch.setattr(racs_module, "TapPlus", _RecordingTap)
    monkeypatch.setattr(racs_module, "require_service", lambda *_a, **_k: None)
    return _RecordingTap


def test_racs_low_reads_both_galactic_parts_of_the_stated_table(recording_tap):
    """The parent asked CASDA for ``casda.racs_dr1_sources_v2021_08_v01``,
    which CASDA no longer knows. RACS-Low DR1 sources are two AS110 tables,
    outside and inside |b| = 5 deg; both are read and their rows joined."""
    sky = loader_registry.loader("racs")(
        "low",
        0.1,
        precision=PRECISION,
        table="sources",
        flux_quantity="integrated",
        spectral_index="fixed",
        fixed_spectral_index=0.0,
    )
    tables = [re.search(r"FROM (\S+)", q).group(1) for q in recording_tap.queries]
    assert tables == list(RACS_CATALOGS["low"].tables["sources"].tap_tables)
    assert tables == [
        "AS110.racs_dr1_sources_galacticcut_v2021_08_v02",
        "AS110.racs_dr1_sources_galacticregion_v2021_08_v02",
    ]
    assert all("WHERE total_flux_source >=" in q for q in recording_tap.queries)
    assert sorted(np.asarray(sky.point.flux).tolist()) == [0.3, 0.4]
    assert "table=sources, flux_quantity=integrated" in sky.provenance.notes


@pytest.mark.parametrize(
    ("band", "table", "quantity", "expected_table", "expected_column"),
    [
        (
            "low",
            "components",
            "peak",
            "AS110.racs_dr1_gaussians_galacticcut_v2021_08_v02",
            "peak_flux",
        ),
        (
            "low",
            "components",
            "integrated",
            "AS110.racs_dr1_gaussians_galacticcut_v2021_08_v02",
            "total_flux_gaussian",
        ),
        ("mid", "sources", "integrated", "AS110.racs_mid_sources_v01", "total_flux"),
        ("mid", "components", "peak", "AS110.racs_mid_components_v01", "peak_flux"),
        (
            "high",
            "components",
            "integrated",
            "AS110.racs_high_components_v01",
            "total_flux",
        ),
    ],
)
def test_racs_table_and_flux_column_follow_the_statement(
    recording_tap, band, table, quantity, expected_table, expected_column
):
    loader_registry.loader("racs")(
        band,
        0.1,
        precision=PRECISION,
        table=table,
        flux_quantity=quantity,
        spectral_index="fixed",
        fixed_spectral_index=0.0,
    )
    first = recording_tap.queries[0]
    assert f"FROM {expected_table}" in first
    assert f"WHERE {expected_column} >=" in first
    assert first.startswith("SELECT TOP 1000000 ra, dec, ")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"flux_quantity": "peak"}, "table is required, with no default"),
        ({"table": "sources"}, "flux_quantity is required, with no default"),
        ({"table": "islands", "flux_quantity": "peak"}, "'sources' or 'components'"),
    ],
)
def test_racs_refuses_a_missing_or_unknown_statement(recording_tap, kwargs, match):
    with pytest.raises(ValueError, match=match):
        loader_registry.loader("racs")("mid", 0.1, precision=PRECISION, **kwargs)
    assert recording_tap.queries == []


def test_yaml_racs_requires_its_table():
    with pytest.raises(ValueError, match="table"):
        parse_sky_source_config({"kind": "racs", "flux_quantity": "peak"})
    with pytest.raises(ValueError, match="table is required"):
        parse_sky_source_config(
            {"kind": "racs_mid", "options": {"flux_quantity": "peak"}}
        )


def test_racs_sends_the_flux_limit_in_the_column_unit(recording_tap):
    """The RACS flux columns are mJy (CASDA TAP_SCHEMA): 0.1 Jy is sent as
    100, never as 0.1."""
    loader_registry.loader("racs")(
        "mid",
        0.1,
        precision=PRECISION,
        table="components",
        flux_quantity="peak",
        spectral_index="fixed",
        fixed_spectral_index=0.0,
    )
    (query,) = recording_tap.queries
    sent = float(re.search(r"WHERE peak_flux >= (\S+)", query).group(1))
    assert math.isclose(sent, 100.0, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("kind", "quantity"), [("nvss", "peak"), ("vlssr", "integrated"), ("3c", "peak")]
)
def test_yaml_refuses_a_quantity_the_catalogue_does_not_publish(kind, quantity):
    """The parent accepted it at validation and refused it only at load."""
    with pytest.raises(ValueError, match=f"publishes no '{quantity}' flux"):
        parse_sky_source_config(
            {
                "kind": kind,
                "options": {
                    "vizier_host": VIZIER_HOST,
                    "flux_limit": 0.01,
                    "flux_quantity": quantity,
                    "spectral_index": "fixed",
                    "fixed_spectral_index": -0.7,
                    **({"source_sizes": "none"} if kind == "nvss" else {}),
                },
            }
        )
