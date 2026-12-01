"""Tests for the strict scientific ``realistic_foreground`` recipe."""

from __future__ import annotations

import importlib
import inspect
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    MonopoleConvention,
    SkyCoverage,
    SkyRegion,
    realistic_foreground_sky,
)
from radiosim.core.sky.containers.constants import (
    DEFAULT_BRIGHT_CATALOG_FLUX_MIN_JY,
    DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
)
from radiosim.core.sky.containers.model import SkyFormat, SkyModel
from radiosim.io.config import RealisticForegroundSourceConfig
from tests.fixtures import realistic_foreground_answers as gleam_answers


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.standard()


@pytest.fixture
def fake_pygdsm(monkeypatch):
    """Install a deterministic fake pygdsm model so recipe tests stay local."""
    import radiosim.core.sky.loaders.diffuse as diffuse_mod

    class _FakePyGDSM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def generate(self, freq):
            base = 10.0
            if self.kwargs.get("include_cmb", False):
                base += 2.7255
            return np.full(hp.nside2npix(32), base, dtype=np.float64)

    monkeypatch.setattr(diffuse_mod, "_resolve_model_class", lambda _p: _FakePyGDSM)


def test_recipe_defaults_reference_named_constants():
    sig = inspect.signature(realistic_foreground_sky)
    assert (
        sig.parameters["bright_catalog_flux_min_jy"].default
        == DEFAULT_BRIGHT_CATALOG_FLUX_MIN_JY
    )
    assert (
        sig.parameters["confusion_spectral_index_dist"].default
        == DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST
    )


def test_config_and_recipe_defaults_agree():
    config = RealisticForegroundSourceConfig(
        kind="realistic_foreground",
        diffuse="haslam",
        bright_catalogs="gleam",
    )
    assert config.bright_catalog_flux_min_jy == DEFAULT_BRIGHT_CATALOG_FLUX_MIN_JY
    assert config.confusion_spectral_index_dist == DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST


def test_recipe_module_imports_without_cycle():
    module = importlib.import_module("radiosim.core.sky.recipes.realistic_foreground")
    assert hasattr(module, "load_poisson_confusion")


def _catalog_kwargs(**overrides):
    defaults = {
        "num_sources": 10,
        "flux_max": 20.0,
        "dec_deg": -30.0,
        "dec_range_deg": 30.0,
        "reference_frequency_hz": 200e6,
        "seed": 11,
        "distribution": "random",
    }
    defaults.update(overrides)
    return defaults


class TestRecipeHappyPath:
    def test_haslam_plus_test_sources_region_is_partial_sky(
        self, precision, fake_pygdsm
    ):
        sky = realistic_foreground_sky(
            diffuse="haslam",
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(),
            bright_catalog_flux_min_jy=3.5,
            frequencies=np.array([150e6, 160e6]),
            nside=32,
            region=SkyRegion.cone(180.0, -30.0, 10.0),
            seed=42,
            precision=precision,
        )

        assert SkyFormat.HEALPIX in sky.formats
        assert sky.healpix is not None
        assert sky.healpix.nside == 32
        assert sky.n_frequencies == 2
        assert sky.provenance.monopole_convention is MonopoleConvention.ABSOLUTE_NO_CMB
        assert sky.provenance.sky_coverage is SkyCoverage.PARTIAL_SKY
        assert sky.provenance.coverage_fraction is not None
        assert 0.0 < sky.provenance.coverage_fraction < 1.0
        assert sky.provenance.monopole_k is None

    def test_include_cmb_promotes_convention_without_double_add(
        self, precision, fake_pygdsm
    ):
        base_kwargs = {
            "diffuse": "haslam",
            "bright_catalogs": "test_sources",
            "bright_catalog_kwargs": _catalog_kwargs(seed=3),
            "bright_catalog_flux_min_jy": 3.5,
            "frequencies": np.array([150e6]),
            "nside": 16,
            "precision": precision,
        }
        sky_no_cmb = realistic_foreground_sky(include_cmb=False, **base_kwargs)
        sky_with_cmb = realistic_foreground_sky(include_cmb=True, **base_kwargs)

        assert (
            sky_with_cmb.provenance.monopole_convention
            is MonopoleConvention.ABSOLUTE_WITH_CMB
        )
        assert sky_no_cmb.provenance.sky_coverage is SkyCoverage.FULL_SKY
        assert sky_with_cmb.provenance.sky_coverage is SkyCoverage.FULL_SKY
        assert sky_with_cmb.healpix.maps[0].mean() == pytest.approx(
            sky_no_cmb.healpix.maps[0].mean() + 2.7255,
            rel=1e-4,
        )
        assert sky_with_cmb.provenance.monopole_k == pytest.approx(
            sky_no_cmb.provenance.monopole_k + 2.7255,
            rel=1e-4,
        )

    def test_gsm2016_rejected_in_scientific_mode(self, precision, fake_pygdsm):
        with pytest.raises(ValueError, match="only accepts pre-subtracted diffuse"):
            realistic_foreground_sky(
                diffuse="gsm2016",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(seed=5),
                bright_catalog_flux_min_jy=3.5,
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
            )


class TestThresholdChain:
    def test_catalog_floor_below_scaled_haslam_cut_raises(self, precision, fake_pygdsm):
        with pytest.raises(ValueError, match="Threshold-chain violation"):
            realistic_foreground_sky(
                diffuse="haslam",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(seed=7),
                bright_catalog_flux_min_jy=2.0,
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
            )

    def test_confusion_requires_fully_subtracted_diffuse(self, precision, fake_pygdsm):
        with pytest.raises(ValueError, match="source_subtraction=ALL"):
            realistic_foreground_sky(
                diffuse="haslam",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(seed=7),
                bright_catalog_flux_min_jy=4.0,
                confusion_flux_range_jy=(0.1, 3.0),
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
            )


class TestRegistryIntegration:
    def test_recipe_is_a_registered_loader(self):
        from radiosim.core.sky.registry import loader_registry

        loader = loader_registry.loader("realistic_foreground")
        assert loader.__name__ == "realistic_foreground_sky"
        definition = loader_registry.definition("realistic_foreground")
        assert definition.category == "synthetic"
        assert definition.representations == ("healpix_map",)

    def test_yaml_config_parses(self):
        from radiosim.io.config import parse_sky_source_config

        spec = parse_sky_source_config(
            {
                "kind": "realistic_foreground",
                "diffuse": "haslam",
                "bright_catalogs": "gleam",
                "bright_catalog_flux_min_jy": 3.5,
                "nside": 128,
            }
        )
        assert spec.kind == "realistic_foreground"
        assert spec.bright_catalog_flux_min_jy == pytest.approx(3.5)
        assert spec.confusion_dn_ds == "franzen2019_gleam_154mhz"

    def test_provenance_override_in_yaml(self, precision):
        """A provenance_override dict on any SkySourceConfig is forwarded."""
        from radiosim.core.sky.registry import loader_registry
        from radiosim.io.config import parse_sky_source_config

        spec = parse_sky_source_config(
            {
                "kind": "test_sources",
                "num_sources": 3,
                "flux_min": 1.0,
                "flux_max": 5.0,
                "provenance_override": {
                    "monopole_convention": "absolute_no_cmb",
                    "sky_coverage": "full_sky",
                    "coverage_fraction": 1.0,
                    "notes": "from-yaml",
                },
            }
        )
        name, kwargs = spec.to_loader_request()
        loader = loader_registry.resolve_callable(name)
        sky = loader(precision=precision, **kwargs)
        assert sky.provenance.notes == "from-yaml"
        assert sky.provenance.monopole_convention is MonopoleConvention.ABSOLUTE_NO_CMB
        assert sky.provenance.sky_coverage is SkyCoverage.FULL_SKY


class TestBrightCatalogFluxFloorDispatch:
    def test_loader_without_flux_floor_rejected_without_explicit_equivalent(
        self, precision, monkeypatch
    ):
        from radiosim.core.sky.recipes import realistic_foreground as recipe_mod

        def fake_loader(*, precision, brightness_conversion):
            raise AssertionError("loader should not be called")

        class _Resolved:
            definition = type("Definition", (), {"loader": staticmethod(fake_loader)})

            def __call__(self, **kwargs):
                return fake_loader(**kwargs)

        monkeypatch.setattr(
            recipe_mod.loader_registry, "resolve_callable", lambda name: _Resolved()
        )

        with pytest.raises(
            ValueError, match="does not accept 'flux_limit' or 'flux_min'"
        ):
            recipe_mod._load_bright_catalog(
                "fake",
                3.5,
                region=None,
                precision=precision,
                brightness_conversion="rayleigh-jeans",
                extra_kwargs=None,
            )

    def test_loader_without_flux_floor_allows_explicit_equivalent(
        self, precision, monkeypatch
    ):
        from radiosim.core.sky.recipes import realistic_foreground as recipe_mod

        seen = {}

        def fake_loader(*, precision, brightness_conversion, min_flux_jy):
            seen.update(
                precision=precision,
                brightness_conversion=brightness_conversion,
                min_flux_jy=min_flux_jy,
            )
            return object()

        class _Resolved:
            definition = type("Definition", (), {"loader": staticmethod(fake_loader)})

            def __call__(self, **kwargs):
                return fake_loader(**kwargs)

        monkeypatch.setattr(
            recipe_mod.loader_registry, "resolve_callable", lambda name: _Resolved()
        )

        result = recipe_mod._load_bright_catalog(
            "fake",
            3.5,
            region=None,
            precision=precision,
            brightness_conversion="rayleigh-jeans",
            extra_kwargs={"min_flux_jy": 4.0},
        )

        assert result is not None
        assert seen["min_flux_jy"] == pytest.approx(4.0)


@pytest.fixture
def fake_pysm3(monkeypatch):
    """Install a minimal in-memory pysm3 so the recipe's PySM3 path stays local."""
    import sys
    import types

    units = types.ModuleType("pysm3.units")
    units.Hz = 1.0
    units.K_RJ = object()
    units.cmb_equivalencies = lambda _freq: []

    class _Emission:
        def __init__(self, data):
            self._data = data

        def to(self, *_args, **_kwargs):
            return self._data

    class _Sky:
        def __init__(self, nside, preset_strings):
            self._npix = hp.nside2npix(nside)

        def get_emission(self, _freq):
            return _Emission(np.full((3, self._npix), 10.0))

    pysm3 = types.ModuleType("pysm3")
    pysm3.Sky = _Sky
    pysm3.units = units
    monkeypatch.setitem(sys.modules, "pysm3", pysm3)
    monkeypatch.setitem(sys.modules, "pysm3.units", units)


def _smooth_template_provenance():
    from radiosim.core.sky import SkyProvenance, SourceSubtractionStatus

    return SkyProvenance(
        monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        sky_coverage=SkyCoverage.FULL_SKY,
        source_subtraction=SourceSubtractionStatus.ALL,
    )


class TestRecipeDefaultsAndOptions:
    def test_default_floor_covers_default_haslam_cut_at_default_gleam_frequency(self):
        """Pure threshold arithmetic from registry metadata; no loading."""
        from radiosim.core.sky.registry.catalogs import (
            DIFFUSE_MODELS,
            VIZIER_POINT_CATALOGS,
        )
        from radiosim.core.sky.support.healpix_geometry import scale_flux_power_law

        haslam = DIFFUSE_MODELS["haslam"]
        scaled = scale_flux_power_law(
            haslam.source_subtracted_above_jy,
            haslam.source_subtraction_freq_hz,
            VIZIER_POINT_CATALOGS["gleam_egc"].freq_mhz * 1e6,
        )
        assert scaled == pytest.approx(3.2944, abs=1e-4)
        assert scaled <= DEFAULT_BRIGHT_CATALOG_FLUX_MIN_JY

    def test_default_floor_passes_threshold_chain_at_200_mhz(
        self, precision, fake_pygdsm
    ):
        sky = realistic_foreground_sky(
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(reference_frequency_hz=200e6),
            frequencies=np.array([150e6]),
            nside=16,
            precision=precision,
        )
        assert sky.healpix is not None
        assert sky.brightness_conversion.value == "rayleigh-jeans"

    def test_pysm3_does_not_receive_include_cmb(
        self, precision, fake_pysm3, monkeypatch
    ):
        # Without a declared subtraction PySM3 now reaches the readiness check
        # (previously: TypeError on include_cmb).
        with pytest.raises(ValueError, match="only accepts pre-subtracted diffuse"):
            realistic_foreground_sky(
                diffuse="pysm3",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(),
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
            )

    def test_pysm3_with_declared_provenance_builds(self, precision, fake_pysm3):
        sky = realistic_foreground_sky(
            diffuse="pysm3",
            diffuse_kwargs={"provenance": _smooth_template_provenance()},
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(),
            frequencies=np.array([150e6]),
            nside=16,
            precision=precision,
        )
        assert sky.healpix is not None

    def test_pysm3_include_cmb_rejected_with_component_hint(
        self, precision, fake_pysm3
    ):
        with pytest.raises(ValueError, match="'c1'"):
            realistic_foreground_sky(
                diffuse="pysm3",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(),
                frequencies=np.array([150e6]),
                nside=16,
                include_cmb=True,
                precision=precision,
            )

    def test_multiple_bright_catalogs_rejected(self, precision):
        with pytest.raises(ValueError, match="exactly one bright catalog"):
            realistic_foreground_sky(
                bright_catalogs=["gleam", "nvss"],
                frequencies=np.array([150e6]),
                precision=precision,
            )

    def test_unknown_confusion_preset_rejected_before_loading(self, precision):
        # No fake loaders installed: the preset must fail before any load.
        with pytest.raises(KeyError, match="no_such_preset"):
            realistic_foreground_sky(
                confusion_flux_range_jy=(0.1, 3.3),
                confusion_dn_ds="no_such_preset",
                frequencies=np.array([150e6]),
                precision=precision,
            )

    def test_confusion_preset_frequency_mismatch_rejected(self, precision, fake_pygdsm):
        with pytest.raises(ValueError, match="calibrated at 154.000 MHz"):
            realistic_foreground_sky(
                diffuse="haslam",
                diffuse_kwargs={"provenance": _smooth_template_provenance()},
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(reference_frequency_hz=200e6),
                confusion_flux_range_jy=(1.0, 3.3),
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
            )

    def test_confusion_at_matching_preset_frequency_builds(
        self, precision, fake_pygdsm
    ):
        sky = realistic_foreground_sky(
            diffuse="haslam",
            diffuse_kwargs={"provenance": _smooth_template_provenance()},
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(reference_frequency_hz=154e6),
            confusion_flux_range_jy=(1.0, 3.3),
            frequencies=np.array([150e6]),
            nside=16,
            region=SkyRegion.cone(180.0, -30.0, 10.0),
            seed=1,
            precision=precision,
        )
        assert sky.healpix is not None


# ---------------------------------------------------------------------------
# The whole-sky bright catalog at the recipe's literal defaults
# ---------------------------------------------------------------------------
#
# The VizieR loaders refuse a load with no region, no max_rows and no
# allow_full_catalog=True. The recipe's defaults (haslam + gleam, 3.3 Jy, no
# region) asked for exactly that, so on the parent commit every call below
# that leaves the bright catalog unbounded raised the loader's ValueError
# ("requires region=..., max_rows=..., or allow_full_catalog=True"). GLEAM is
# answered offline by ``tests/fixtures/realistic_foreground_answers.py`` from
# answers the CfA mirror served on 2026-11-26; expected rows are read from the
# text of those answers.

_FULL_CATALOG_REFUSAL = (
    r"requires region=\.\.\., max_rows=\.\.\., or allow_full_catalog=True"
)
_Rows = list[tuple[float, float, float]]
_Replay = type[gleam_answers.ReplayGleamVizier]


def _recipe_module() -> Any:
    return importlib.import_module("radiosim.core.sky.recipes.realistic_foreground")


def _load_bright_catalog(name: str, **kwargs: Any) -> Any:
    """The recipe's private bright-catalog dispatcher."""
    load: Callable[..., Any] = _recipe_module()._load_bright_catalog
    return load(name, 3.3, brightness_conversion="rayleigh-jeans", **kwargs)


@pytest.fixture
def gleam_replay(monkeypatch: pytest.MonkeyPatch) -> _Replay:
    return gleam_answers.install_replay(monkeypatch)


@pytest.fixture
def recipe_components(monkeypatch: pytest.MonkeyPatch) -> list[list[SkyModel]]:
    """The components the recipe hands ``prepare_sky_model``, recorded on the
    way through to the real function."""
    recipe_mod = _recipe_module()
    seen: list[list[SkyModel]] = []
    real: Callable[..., SkyModel] = recipe_mod.prepare_sky_model

    def recording(components: list[SkyModel], **kwargs: Any) -> SkyModel:
        seen.append(list(components))
        return real(components, **kwargs)

    monkeypatch.setattr(recipe_mod, "prepare_sky_model", recording)
    return seen


@pytest.fixture
def gleam_loader_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The keyword arguments the GLEAM loader passes the VizieR loader."""
    point_catalogs = importlib.import_module(
        "radiosim.core.sky.loaders.vizier.point_catalogs"
    )
    calls: list[dict[str, Any]] = []
    real: Callable[..., SkyModel] = point_catalogs._load_from_vizier_catalog

    def recording(*args: Any, **kwargs: Any) -> SkyModel:
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(point_catalogs, "_load_from_vizier_catalog", recording)
    return calls


def _expected_rows(name: str) -> _Rows:
    """(RA rad, Dec rad, flux Jy) of each row of a captured answer, from its
    text: GLEAM ``Fpwide`` is in Jy and the positions in degrees."""
    out: _Rows = []
    for row in gleam_answers.answer_rows(name):
        ra, dec, flux, _alpha = gleam_answers.row_cells(row)
        out.append((math.radians(float(ra)), math.radians(float(dec)), float(flux)))
    return sorted(out)


def _bright_rows(components: list[list[SkyModel]]) -> _Rows:
    (layers,) = components
    _diffuse, bright = layers
    point = bright.point
    assert point is not None
    ra: list[float] = np.asarray(point.ra_rad, dtype=np.float64).tolist()
    dec: list[float] = np.asarray(point.dec_rad, dtype=np.float64).tolist()
    flux: list[float] = np.asarray(point.flux, dtype=np.float64).tolist()
    return sorted(zip(ra, dec, flux, strict=True))


def _assert_rows(got: _Rows, want: _Rows) -> None:
    """Fluxes exactly (``float`` of the text, factor 1 Jy); positions to
    1e-15 rad, the loader's degree-to-radian conversion being its own."""
    assert len(got) == len(want)
    got_a, want_a = np.array(got), np.array(want)
    np.testing.assert_allclose(got_a[:, :2], want_a[:, :2], rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(got_a[:, 2], want_a[:, 2])


def _recorded_request(name: str) -> dict[str, Any]:
    request: dict[str, Any] = gleam_answers.capture_log()[name]["request"]
    return request


def _maps(sky: SkyModel) -> np.ndarray:
    assert sky.healpix is not None
    return np.asarray(sky.healpix.maps)


class TestWholeSkyBrightCatalog:
    def test_replay_answers_the_recorded_requests_with_the_servers_rows(
        self, gleam_replay: _Replay
    ) -> None:
        """The double is the server on every recorded request: it honours the
        flux cut (rows 3.0 to 3.3 Jy dropped), the cone and the row limit."""
        # astropy ships no type information.
        units: Any = importlib.import_module("astropy.units")
        coordinates: Any = importlib.import_module("astropy.coordinates")
        degree: Any = units.deg
        cone_center = coordinates.SkyCoord(180.0 * degree, -30.0 * degree, frame="icrs")
        for name in (
            gleam_answers.WHOLE_SKY,
            gleam_answers.MAX_ROWS_50,
            gleam_answers.CONE,
        ):
            request = _recorded_request(name)
            double = gleam_replay(request["columns"], request["row_limit"])
            double.column_filters = dict(request["filters"])
            if name == gleam_answers.CONE:
                answer = double.query_region_async(
                    cone_center, catalog=request["catalog"], radius=10.0 * degree
                )
            else:
                answer = double.get_catalogs_async(request["catalog"])
            rows = re.findall(rb"<TR>.*?</TR>\n", answer.content, flags=re.S)
            assert rows == gleam_answers.answer_rows(name), name
        assert len(gleam_answers.answer_rows(gleam_answers.SUPERSET)) == 2080
        assert len(gleam_answers.answer_rows(gleam_answers.WHOLE_SKY)) == 1745

    def test_recipe_builds_at_its_literal_defaults(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
    ) -> None:
        """No keyword beyond the two required ones. Parent: the loader's
        full-catalogue ValueError."""
        sky = realistic_foreground_sky(
            frequencies=np.array([150e6]), precision=precision
        )

        assert sky.healpix is not None and sky.healpix.nside == 128
        assert sky.provenance.sky_coverage is SkyCoverage.FULL_SKY
        (request,) = gleam_replay.requests
        recorded = _recorded_request(gleam_answers.WHOLE_SKY)
        assert request["method"] == "get_catalogs" and request["center"] is None
        assert request["filters"] == recorded["filters"]
        assert request["row_limit"] == recorded["row_limit"] == -1
        _assert_rows(
            _bright_rows(recipe_components), _expected_rows(gleam_answers.WHOLE_SKY)
        )

    def test_registered_name_builds_at_its_literal_defaults(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
    ) -> None:
        from radiosim.core.sky.registry import loader_registry

        loader = loader_registry.resolve_callable("realistic_foreground")
        sky: SkyModel = loader(frequencies=np.array([150e6]), precision=precision)

        assert sky.healpix is not None
        _assert_rows(
            _bright_rows(recipe_components), _expected_rows(gleam_answers.WHOLE_SKY)
        )

    def test_yaml_source_with_only_its_kind_builds(
        self,
        tmp_path: Path,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
    ) -> None:
        """``sky_model.sources: [{kind: realistic_foreground}]`` through
        ``Simulator.setup()``. Loading runs on a thread so the doubles apply."""
        from radiosim.api.simulator import Simulator

        layout = Path(__file__).parents[3] / "antenna_layout_examples" / "hera_5.txt"
        data: dict[str, object] = {
            "instrument": {
                "source": {
                    "kind": "layout_file",
                    "path": str(layout),
                    "format": "radiosim",
                    "telescope_name": "HERA",
                },
                "location": {
                    "longitude_deg": 21.4283,
                    "latitude_deg": -30.72152,
                    "height_m": 1073.0,
                },
                "default_diameter_m": 14.0,
            },
            "obs_time": {
                "start_time": "2026-01-01T00:00:00",
                "duration_seconds": 60.0,
                "time_step_seconds": 60.0,
            },
            "obs_frequency": {
                "mode": "grid",
                "starting_frequency": 150.0,
                "frequency_interval": 1.0,
                "frequency_bandwidth": 1.0,
                "channel_width": 1.0,
                "frequency_unit": "MHz",
            },
            "sky_model": {"sources": [{"kind": "realistic_foreground"}]},
            "visibility": {"sky_representation": "healpix_map"},
            "execution": {"sky_loading": {"executor": "thread", "max_workers": 1}},
            "workflow": {"output_dir": str(tmp_path), "save_results": False},
        }
        _ = Simulator.from_mapping(data, base_dir=tmp_path).setup()

        assert len(gleam_replay.requests) == 1
        _assert_rows(
            _bright_rows(recipe_components), _expected_rows(gleam_answers.WHOLE_SKY)
        )

    def test_explicit_allow_full_catalog_true_is_the_default_model(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        gleam_loader_calls: list[dict[str, Any]],
    ) -> None:
        frequencies = np.array([150e6])
        default = realistic_foreground_sky(
            frequencies=frequencies, nside=16, precision=precision
        )
        explicit = realistic_foreground_sky(
            frequencies=frequencies,
            nside=16,
            bright_catalog_kwargs={"allow_full_catalog": True},
            precision=precision,
        )
        flags = [call["allow_full_catalog"] for call in gleam_loader_calls]
        assert flags == [True, True]
        assert gleam_replay.requests[0] == gleam_replay.requests[1]
        assert _maps(explicit).dtype == _maps(default).dtype
        np.testing.assert_array_equal(_maps(explicit), _maps(default))
        assert explicit.provenance == default.provenance

    def test_explicit_allow_full_catalog_false_restores_the_refusal(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
    ) -> None:
        with pytest.raises(ValueError, match=_FULL_CATALOG_REFUSAL):
            _ = realistic_foreground_sky(
                frequencies=np.array([150e6]),
                nside=16,
                bright_catalog_kwargs={"allow_full_catalog": False},
                precision=precision,
            )
        assert gleam_replay.requests == []

    def test_explicit_max_rows_caps_the_load_without_the_opt_in(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
        gleam_loader_calls: list[dict[str, Any]],
    ) -> None:
        _ = realistic_foreground_sky(
            frequencies=np.array([150e6]),
            nside=16,
            bright_catalog_kwargs={"max_rows": 50},
            precision=precision,
        )
        (call,) = gleam_loader_calls
        assert call["max_rows"] == 50 and call["allow_full_catalog"] is False
        (request,) = gleam_replay.requests
        assert request["row_limit"] == 50
        _assert_rows(
            _bright_rows(recipe_components), _expected_rows(gleam_answers.MAX_ROWS_50)
        )

    def test_a_region_restricts_the_load_without_the_opt_in(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
        gleam_loader_calls: list[dict[str, Any]],
    ) -> None:
        sky = realistic_foreground_sky(
            frequencies=np.array([150e6]),
            nside=16,
            region=SkyRegion.cone(180.0, -30.0, 10.0),
            precision=precision,
        )
        assert sky.healpix is not None
        (call,) = gleam_loader_calls
        assert call["region"] is not None and call["allow_full_catalog"] is False
        (request,) = gleam_replay.requests
        assert request["method"] == "query_region"
        assert request["filters"] == _recorded_request(gleam_answers.CONE)["filters"]
        _assert_rows(
            _bright_rows(recipe_components), _expected_rows(gleam_answers.CONE)
        )

    @pytest.mark.parametrize(
        "name",
        [
            "gleam_x_dr2",
            "nvss",
            "tgss",
            "wenss",
            "sumss",
            "vlssr",
            "3c",
            "vlass",
            "mals",
            "lotss",
        ],
    )
    def test_every_guarded_catalog_is_opted_in(
        self, precision: PrecisionConfig, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        """Each registered VizieR point catalog the recipe accepts has the
        guard and is passed ``allow_full_catalog=True`` (stopped at the fetch;
        parent: every name raised the refusal)."""
        vizier_core = importlib.import_module("radiosim.core.sky.loaders.vizier.core")

        class _Fetched(Exception):
            pass

        def fetch(**kwargs: Any) -> None:
            assert kwargs["allow_full_catalog"] is True
            assert kwargs["region"] is None and kwargs["max_rows"] is None
            raise _Fetched

        monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", fetch)
        with pytest.raises(_Fetched):
            _load_bright_catalog(
                name, region=None, precision=precision, extra_kwargs=None
            )


def _guarded_loader(
    flux_limit: float = 1.0,
    brightness_conversion: str = "rayleigh-jeans",
    *,
    precision: PrecisionConfig,
    region: object = None,
    max_rows: int | None = None,
    allow_full_catalog: bool = False,
) -> dict[str, object]:
    """A loader shaped like the VizieR ones, returning what it was given."""
    return {
        "flux_limit": flux_limit,
        "region": region,
        "max_rows": max_rows,
        "allow_full_catalog": allow_full_catalog,
    }


class TestWholeSkyOptInPrecedence:
    """Which keyword the recipe adds, on loaders recording what they get."""

    @staticmethod
    def _call(
        monkeypatch: pytest.MonkeyPatch,
        precision: PrecisionConfig,
        loader: Callable[..., object],
        *,
        region: object = None,
        extra: dict[str, object] | None = None,
    ) -> Any:
        class _Resolved:
            definition = type("Definition", (), {"loader": staticmethod(loader)})

            def __call__(self, **kwargs: object) -> object:
                return loader(**kwargs)

        def resolve(_name: str) -> _Resolved:
            return _Resolved()

        recipe_mod = _recipe_module()
        monkeypatch.setattr(recipe_mod.loader_registry, "resolve_callable", resolve)
        return _load_bright_catalog(
            "fake", region=region, precision=precision, extra_kwargs=extra
        )

    @pytest.mark.parametrize(
        ("region", "extra", "expected"),
        [
            (None, None, {"allow_full_catalog": True}),
            ("cone", None, {"allow_full_catalog": False, "region": "cone"}),
            (None, {"max_rows": 7}, {"allow_full_catalog": False, "max_rows": 7}),
            (None, {"allow_full_catalog": False}, {"allow_full_catalog": False}),
            (None, {"allow_full_catalog": True}, {"allow_full_catalog": True}),
            (None, {"region": "box"}, {"allow_full_catalog": False, "region": "box"}),
            (
                None,
                {"flux_limit": 10.0},
                {"allow_full_catalog": True, "flux_limit": 10.0},
            ),
        ],
        ids=[
            "none",
            "region",
            "max_rows",
            "explicit-false",
            "explicit-true",
            "catalog-only-region",
            "explicit-floor",
        ],
    )
    def test_guarded_loader(
        self,
        precision: PrecisionConfig,
        monkeypatch: pytest.MonkeyPatch,
        region: object,
        extra: dict[str, object] | None,
        expected: dict[str, object],
    ) -> None:
        got = self._call(
            monkeypatch, precision, _guarded_loader, region=region, extra=extra
        )
        want = {"flux_limit": 3.3, "region": None, "max_rows": None, **expected}
        assert got == want

    def test_loader_without_the_guard_gets_no_opt_in(
        self, precision: PrecisionConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RACS-shaped: a TAP loader with a default ``max_rows`` and no
        ``allow_full_catalog`` parameter is called exactly as before."""
        seen: dict[str, object] = {}

        def loader(
            band: str = "low",
            flux_limit: float = 1.0,
            max_rows: int = 1_000_000,
            brightness_conversion: str = "rayleigh-jeans",
            *,
            precision: PrecisionConfig,
            region: object = None,
        ) -> object:
            seen.update(
                band=band,
                flux_limit=flux_limit,
                max_rows=max_rows,
                brightness_conversion=brightness_conversion,
                region=region,
            )
            return object()

        _ = self._call(monkeypatch, precision, loader)
        assert seen == {
            "band": "low",
            "flux_limit": 3.3,
            "max_rows": 1_000_000,
            "brightness_conversion": "rayleigh-jeans",
            "region": None,
        }

    def test_the_opt_in_is_logged_with_the_floor(
        self,
        precision: PrecisionConfig,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import logging

        with caplog.at_level(logging.INFO):
            _ = self._call(monkeypatch, precision, _guarded_loader)
        (record,) = [r for r in caplog.records if "whole sky" in r.getMessage()]
        assert "'fake'" in record.getMessage() and "3.3 Jy" in record.getMessage()
        assert record.levelno == logging.INFO


def test_yaml_bright_catalog_kwargs_accept_the_opt_in_switches() -> None:
    from radiosim.io.config import parse_sky_source_config

    spec = parse_sky_source_config(
        {
            "kind": "realistic_foreground",
            "bright_catalog_kwargs": {"allow_full_catalog": False, "max_rows": 5},
        }
    )
    _name, kwargs = spec.to_loader_request(frequencies=[150e6])
    assert kwargs["bright_catalog_kwargs"] == {
        "allow_full_catalog": False,
        "max_rows": 5,
    }
