"""Tests for catalog metadata Pydantic models and entries."""

import inspect
import re
from typing import NoReturn

import pytest
import requests
from pydantic import ValidationError

import radiosim.core.sky.loaders.vizier.racs as racs_mod
from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.operations.region import SkyRegion
from radiosim.core.sky.registry import (
    CASDA_TAP_URL,
    DIFFUSE_MODELS,
    RACS_CATALOGS,
    VIZIER_POINT_CATALOGS,
    CatalogFluxColumn,
    DiffuseModelEntry,
    RacsCatalogEntry,
    RacsTable,
    VizierCatalogEntry,
    load_catalog_footprint_asset,
)
from tests.support.catalogue_conventions import stated

# =========================================================================
# Schema enforcement: missing required fields raise ValidationError
# =========================================================================


class TestSchemaEnforcement:
    """Pydantic models reject entries with missing required fields."""

    def test_vizier_missing_vizier_id(self):
        with pytest.raises(ValidationError):
            VizierCatalogEntry(
                vizier_table="VIII/97/catalog",
                description="test",
                ra_col="RA",
                dec_col="DEC",
                flux_col="Flux",
                freq_mhz=100.0,
                # vizier_id is missing
            )

    def test_vizier_missing_ra_col(self):
        with pytest.raises(ValidationError):
            VizierCatalogEntry(
                vizier_id="VIII/97",
                vizier_table="VIII/97/catalog",
                description="test",
                dec_col="DEC",
                flux_col="Flux",
                freq_mhz=100.0,
                # ra_col is missing
            )

    def test_vizier_missing_freq_mhz(self):
        with pytest.raises(ValidationError):
            VizierCatalogEntry(
                vizier_id="VIII/97",
                vizier_table="VIII/97/catalog",
                description="test",
                ra_col="RA",
                dec_col="DEC",
                flux_col="Flux",
                # freq_mhz is missing
            )

    def test_racs_missing_tap_table(self):
        with pytest.raises(ValidationError):
            RacsCatalogEntry(
                description="test",
                freq_mhz=887.5,
                ra_col="ra",
                dec_col="dec",
                flux_col="flux",
                # tap_table is missing
            )

    def test_diffuse_missing_class_path(self):
        with pytest.raises(ValidationError):
            DiffuseModelEntry(
                description="test",
                freq_range=(10e6, 94e9),
                # class_path is missing
            )

    def test_diffuse_missing_freq_range(self):
        with pytest.raises(ValidationError):
            DiffuseModelEntry(
                description="test",
                class_path="pygdsm.GlobalSkyModel",
                # freq_range is missing
            )


# =========================================================================
# Immutability: frozen models reject attribute assignment
# =========================================================================


class TestImmutability:
    def test_vizier_frozen(self):
        entry = VIZIER_POINT_CATALOGS["vlssr"]
        with pytest.raises(ValidationError):
            entry.ra_col = "NEW_RA"

    def test_racs_frozen(self):
        entry = RACS_CATALOGS["low"]
        with pytest.raises(ValidationError):
            entry.freq_mhz = 999.0

    def test_diffuse_frozen(self):
        entry = DIFFUSE_MODELS["gsm2008"]
        with pytest.raises(ValidationError):
            entry.class_path = "different.Class"


# =========================================================================
# Catalog entry counts
# =========================================================================


class TestCatalogCounts:
    def test_vizier_count(self):
        assert len(VIZIER_POINT_CATALOGS) == 15

    def test_racs_count(self):
        assert len(RACS_CATALOGS) == 3

    def test_diffuse_count(self):
        assert len(DIFFUSE_MODELS) == 4


# =========================================================================
# Type correctness: all entries are proper model instances
# =========================================================================


class TestTypeCorrectness:
    @pytest.mark.parametrize("name", list(VIZIER_POINT_CATALOGS.keys()))
    def test_vizier_entry_type(self, name):
        assert isinstance(VIZIER_POINT_CATALOGS[name], VizierCatalogEntry)

    @pytest.mark.parametrize("name", list(RACS_CATALOGS.keys()))
    def test_racs_entry_type(self, name):
        assert isinstance(RACS_CATALOGS[name], RacsCatalogEntry)

    @pytest.mark.parametrize("name", list(DIFFUSE_MODELS.keys()))
    def test_diffuse_entry_type(self, name):
        assert isinstance(DIFFUSE_MODELS[name], DiffuseModelEntry)


# =========================================================================
# Field constraints
# =========================================================================


class TestFieldConstraints:
    @pytest.mark.parametrize("name", list(VIZIER_POINT_CATALOGS.keys()))
    def test_vizier_position_frames(self, name):
        """3CR lists B1950 positions (FK4); every other table J2000 ones,
        which a load reads as FK5 or ICRS."""
        entry = VIZIER_POINT_CATALOGS[name]
        expected = ("fk4",) if name == "3c" else ("fk5", "icrs")
        assert entry.position_frames == expected
        assert ("position_frame" in entry.config_fields) is (name != "3c")

    @pytest.mark.parametrize("name", list(VIZIER_POINT_CATALOGS.keys()))
    def test_vizier_flux_units_valid(self, name):
        entry = VIZIER_POINT_CATALOGS[name]
        assert entry.fluxes
        for quantity, flux in entry.fluxes.items():
            assert quantity in ("integrated", "peak")
            # A peak column is per beam, an integrated one is not.
            assert flux.unit.endswith("/beam") == (quantity == "peak"), (
                name,
                quantity,
            )

    @pytest.mark.parametrize("name", list(VIZIER_POINT_CATALOGS.keys()))
    def test_vizier_description_nonempty(self, name):
        assert len(VIZIER_POINT_CATALOGS[name].description) > 0

    @pytest.mark.parametrize("name", list(VIZIER_POINT_CATALOGS.keys()))
    def test_vizier_reference_url_nonempty(self, name):
        assert len(VIZIER_POINT_CATALOGS[name].reference_url) > 0

    @pytest.mark.parametrize("name", list(RACS_CATALOGS.keys()))
    def test_racs_tap_tables_are_the_as110_tables(self, name):
        for table in RACS_CATALOGS[name].tables.values():
            assert all(t.startswith("AS110.racs_") for t in table.tap_tables)

    @pytest.mark.parametrize("name", list(RACS_CATALOGS.keys()))
    def test_racs_reference_url_nonempty(self, name):
        assert len(RACS_CATALOGS[name].reference_url) > 0

    @pytest.mark.parametrize("name", list(DIFFUSE_MODELS.keys()))
    def test_diffuse_class_path_dotted(self, name):
        assert "." in DIFFUSE_MODELS[name].class_path

    @pytest.mark.parametrize("name", list(DIFFUSE_MODELS.keys()))
    def test_diffuse_reference_url_nonempty(self, name):
        assert len(DIFFUSE_MODELS[name].reference_url) > 0

    @pytest.mark.parametrize("name", list(DIFFUSE_MODELS.keys()))
    def test_diffuse_freq_range_ordered(self, name):
        entry = DIFFUSE_MODELS[name]
        assert entry.freq_range[0] < entry.freq_range[1]


# =========================================================================
# Defaults
# =========================================================================


class TestDefaults:
    def test_vizier_defaults(self):
        entry = VizierCatalogEntry(
            vizier_id="TEST/1",
            vizier_table="TEST/1/table",
            description="test",
            ra_col="RA",
            dec_col="DEC",
            fluxes={
                "integrated": CatalogFluxColumn(
                    column="Flux", unit="Jy", description="test"
                )
            },
            freq_mhz=100.0,
        )
        assert entry.vizier_table == "TEST/1/table"
        assert entry.resolve_flux("integrated").unit == "Jy"
        assert entry.spectral_index is None
        assert entry.coords_sexagesimal is False
        assert entry.position_frames == ("fk5", "icrs")
        assert entry.sizes is None
        assert entry.footprint_asset is None
        assert entry.reference_url == ""

    def test_racs_defaults(self):
        table = RacsTable(
            tap_tables=("AS110.test",),
            fluxes={
                "peak": CatalogFluxColumn(
                    column="flux", unit="mJy/beam", description="test"
                )
            },
            description="test",
        )
        entry = RacsCatalogEntry(
            description="test",
            freq_mhz=100.0,
            tables={"sources": table, "components": table},
        )
        assert entry.resolve_table("sources").ra_col == "ra"
        assert entry.footprint_asset is None
        assert entry.reference_url == ""

    def test_diffuse_defaults(self):
        entry = DiffuseModelEntry(
            description="test",
            class_path="some.Module",
            freq_range=(1e6, 1e9),
        )
        assert entry.init_kwargs == {}
        assert entry.reference_url == ""


# =========================================================================
# CASDA TAP URL
# =========================================================================


def test_casda_tap_url():
    assert CASDA_TAP_URL.startswith("https://")


def _failing_tap(error: Exception) -> type:
    """A ``TapPlus`` stand-in whose query raises *error*."""

    class FailingTap:
        def __init__(self, url: str) -> None:
            self.url = url

        def launch_job(self, adql: str) -> NoReturn:
            raise error

    return FailingTap


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("network down"),
        ConnectionResetError("reset by peer"),
        TimeoutError("timed out"),
        requests.ConnectionError("refused"),
        ValueError("schema changed"),
    ],
    ids=lambda error: type(error).__module__ + type(error).__name__,
)
@pytest.mark.parametrize(
    ("region", "named"),
    [
        (SkyRegion.sky_circle(150.0, -30.0, 0.5), "SkyRegion.sky_circle(ra=150.0000°"),
        (None, "no region"),
    ],
    ids=["cone", "no-region"],
)
def test_a_failed_racs_query_names_who_was_asked_what(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    region: SkyRegion | None,
    named: str,
) -> None:
    """The builtin ``ConnectionError`` passed through unnamed, unlike every
    other error of the query and unlike the VizieR loaders."""
    monkeypatch.setattr(racs_mod, "TapPlus", _failing_tap(error))
    with pytest.raises(RuntimeError, match="Failed to fetch RACS-low") as raised:
        _ = racs_mod._run_racs_tap_job(
            "SELECT 1",
            table="casda.racs_dr1_sources_v2021_08_v01",
            region=region,
            band="low",
        )
    expected = f"({CASDA_TAP_URL}, table 'casda.racs_dr1_sources_v2021_08_v01', {named}"
    assert expected in str(raised.value)
    assert raised.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [TypeError("bug"), AttributeError("bug"), NameError("bug")],
    ids=lambda error: type(error).__name__,
)
def test_a_programming_error_of_a_racs_query_is_not_relabelled(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(racs_mod, "TapPlus", _failing_tap(error))
    with pytest.raises(Exception) as raised:
        _ = racs_mod._run_racs_tap_job("SELECT 1", table="t", region=None)
    assert raised.value is error


class _TapAnswer:
    """What ``http.client`` hands astroquery's TAP client."""

    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self.reason = "reason phrase"
        self._body = body

    def getheaders(self) -> list[tuple[str, str]]:
        return [("Content-Type", "text/html")]

    def read(self) -> bytes:
        return self._body


@pytest.mark.parametrize(
    ("status", "named", "schema"),
    [
        (404, "HTTP status 404 (Not Found)", False),
        (503, "HTTP status 503 (Service Unavailable)", False),
        # TAP answers 400 to a query it cannot run: an unknown column is one.
        (400, "HTTP status 400 (Bad Request)", True),
    ],
)
def test_an_http_error_status_of_casda_is_named(
    monkeypatch: pytest.MonkeyPatch, status: int, named: str, schema: bool
) -> None:
    """Through astroquery's own TAP client. The parent called every one of
    these a possible schema change."""

    def answer(*_args: object, **_kwargs: object) -> _TapAnswer:
        return _TapAnswer(status, b"<html><body>server text</body></html>")

    monkeypatch.setattr(
        "astroquery.utils.tap.conn.tapconn.TapConn.execute_tappost", answer
    )
    with pytest.raises(RuntimeError, match="Failed to fetch RACS-low") as raised:
        _ = racs_mod._run_racs_tap_job("SELECT 1", table="t", region=None, band="low")
    text = str(raised.value)
    assert named in text and "server text" in text
    assert ("schema" in text) is schema


def test_load_racs_names_its_table_and_region_on_a_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = ConnectionError("network down")
    monkeypatch.setattr(racs_mod, "require_service", lambda *_a, **_k: None)
    monkeypatch.setattr(racs_mod, "TapPlus", _failing_tap(error))
    region = SkyRegion.sky_circle(150.0, -30.0, 0.5)
    with pytest.raises(RuntimeError) as raised:
        _ = racs_mod.load_racs(
            "low",
            flux_limit=0.1,
            precision=PrecisionConfig.double(),
            region=region,
            **stated("racs_low"),
        )
    table = RACS_CATALOGS["low"].tables["sources"].tap_tables[0]
    assert f"({CASDA_TAP_URL}, table {table!r}, {region!r})" in str(raised.value)
    assert raised.value.__cause__ is error


class TestFootprintAssets:
    @pytest.mark.parametrize(
        "name",
        [
            "tgss",
            "wenss",
            "sumss",
            "nvss",
            "vlass",
            "lotss_dr1",
            "vlssr",
            "lotss_dr2",
            "gleam_egc",
            "gleam_gal",
            "gleam_x_dr1",
            "gleam_x_dr2",
        ],
    )
    def test_vizier_curated_footprint_assets_load(self, name):
        entry = VIZIER_POINT_CATALOGS[name]
        assert entry.footprint_asset is not None
        footprint = load_catalog_footprint_asset(entry.footprint_asset)
        assert footprint.coordinate_frame == "icrs"
        assert 0.0 < footprint.coverage_fraction < 1.0

    @pytest.mark.parametrize(
        "name",
        # mals_dr1, mals_dr2: each row selection carries its own footprint.
        ["mals_dr1", "mals_dr2", "3c"],
    )
    def test_vizier_without_curated_footprint_assets_stay_unset(self, name):
        assert VIZIER_POINT_CATALOGS[name].footprint_asset is None

    @pytest.mark.parametrize("name", ["low", "mid", "high"])
    def test_racs_curated_footprint_assets_load(self, name):
        entry = RACS_CATALOGS[name]
        assert entry.footprint_asset is not None
        footprint = load_catalog_footprint_asset(entry.footprint_asset)
        assert footprint.coordinate_frame == "icrs"
        assert 0.0 < footprint.coverage_fraction < 1.0


class TestFluxUnitConversionFactor:
    """Per-catalog flux unit handling is data-driven in catalogs.py."""

    @pytest.mark.parametrize(
        "name", sorted(set(VIZIER_POINT_CATALOGS) | set(RACS_CATALOGS))
    )
    def test_factor_matches_unit(self, name):
        if name in VIZIER_POINT_CATALOGS:
            fluxes = list(VIZIER_POINT_CATALOGS[name].fluxes.values())
        else:
            fluxes = [
                flux
                for table in RACS_CATALOGS[name].tables.values()
                for flux in table.fluxes.values()
            ]
        for flux in fluxes:
            if flux.unit in ("Jy", "Jy/beam"):
                assert flux.conversion_factor == 1.0
            elif flux.unit in ("mJy", "mJy/beam"):
                assert flux.conversion_factor == 1e-3
            else:  # pragma: no cover - guarded by validator
                pytest.fail(f"Unhandled flux unit {flux.unit!r} on {name}")

    def test_unknown_flux_unit_rejected(self):
        with pytest.raises(ValidationError, match="unknown flux_unit"):
            VizierCatalogEntry(
                vizier_id="VIII/0",
                vizier_table="VIII/0/t",
                description="bogus",
                ra_col="RA",
                dec_col="DEC",
                fluxes={
                    "integrated": CatalogFluxColumn(
                        column="Flux",
                        unit="kJy",  # not in _FLUX_UNIT_DECIMAL_EXPONENT
                        description="bogus",
                    )
                },
                freq_mhz=100.0,
            )


class TestSimpleVizierLoaderRegistration:
    """Each simple-VizieR catalog name resolves to a callable loader."""

    @pytest.mark.parametrize(
        "name",
        ["vlssr", "tgss", "wenss", "sumss", "nvss", "3c", "vlass"],
    )
    def test_loader_callable_via_registry(self, name):
        from radiosim.core.sky.registry import loader_registry

        loader = loader_registry.loader(name)
        assert callable(loader)
        # Definition advertises the canonical config_fields the recipes layer
        # depends on (flux_limit + max_rows + allow_full_catalog).
        meta = loader_registry.meta(name)
        assert "flux_limit" in meta["config_fields"]


# =========================================================================
# Native resolution of the diffuse models
# =========================================================================


class TestDiffuseNativeResolution:
    """Resolutions as the model papers and the loaded data files state them."""

    @pytest.mark.parametrize(
        ("basemap", "degrees"), [("haslam", 1.0), ("wmap", 2.0), ("5deg", 5.1)]
    )
    def test_gsm2008_resolution_follows_the_basemap(self, basemap, degrees):
        entry = DIFFUSE_MODELS["gsm2008"]
        assert entry.resolve_native_resolution_arcmin(basemap=basemap) == (
            pytest.approx(60.0 * degrees, rel=1e-15)
        )

    def test_gsm2008_default_is_its_own_basemap(self):
        entry = DIFFUSE_MODELS["gsm2008"]
        assert entry.init_kwargs["basemap"] == "haslam"
        assert entry.resolve_native_resolution_arcmin() == 60.0

    def test_gsm2008_lists_every_basemap_pygdsm_offers(self):
        pygdsm = pytest.importorskip("pygdsm")
        source = inspect.getsource(pygdsm.GlobalSkyModel.__init__)
        offered = re.search(r"assert basemap in \{(.*?)\}", source)
        assert offered is not None
        assert set(re.findall(r'"(\w+)"', offered.group(1))) == set(
            DIFFUSE_MODELS["gsm2008"].basemap_resolution_arcmin
        )

    def test_gsm2016_is_finer_above_10_ghz(self):
        """Zheng et al. 2017: 56 arcmin below 10 GHz, 24 arcmin above."""
        entry = DIFFUSE_MODELS["gsm2016"]
        assert entry.resolve_native_resolution_arcmin(max_frequency_hz=150e6) == 56.0
        assert entry.resolve_native_resolution_arcmin(max_frequency_hz=10e9) == 56.0
        assert entry.resolve_native_resolution_arcmin(max_frequency_hz=23e9) == 24.0

    def test_lfsm_resolution_is_that_of_the_maps_pygdsm_reads(self):
        pygdsm = pytest.importorskip("pygdsm")
        source = inspect.getsource(pygdsm.LowFrequencySkyModel.__init__)
        read = re.search(r"lfsm_component_maps_([\d.]+)deg", source)
        assert read is not None
        entry = DIFFUSE_MODELS["lfsm"]
        assert entry.native_resolution_arcmin == 60.0 * float(read.group(1)) == 180.0

    def test_unknown_basemap_raises(self):
        for model in ("gsm2008", "lfsm"):
            with pytest.raises(ValueError, match="no resolution for basemap"):
                DIFFUSE_MODELS[model].resolve_native_resolution_arcmin(basemap="nope")

    def test_basemap_table_must_agree_with_the_models_own(self):
        payload = DIFFUSE_MODELS["gsm2008"].model_dump()
        payload["native_resolution_arcmin"] = 56.0
        with pytest.raises(ValidationError, match="not the resolution of its own"):
            DiffuseModelEntry(**payload)
