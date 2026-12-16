"""Tests for the strict scientific ``realistic_foreground`` recipe."""

from __future__ import annotations

import importlib
import inspect
import math
import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    MonopoleConvention,
    SkyCoverage,
    SkyRegion,
    SourceSubtractionStatus,
    realistic_foreground_sky,
)
from radiosim.core.sky.containers.constants import (
    DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST,
)
from radiosim.core.sky.containers.model import SkyFormat, SkyModel
from radiosim.core.sky.support.healpix_geometry import scale_flux_power_law
from radiosim.io.config import RealisticForegroundSourceConfig
from tests.fixtures import realistic_foreground_answers as gleam_answers
from tests.fixtures.configs import visibility_section
from tests.support.catalogue_conventions import former_selection, stated


@pytest.fixture(autouse=True)
def _probe_no_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cached template data is read without asking whether its host answers."""

    def unreachable(_host: str, _port: int, _timeout: float) -> bool:
        return False

    monkeypatch.setattr("radiosim.utils.network._check_socket", unreachable)


# The VizieR host every load of this file states (no request leaves the
# test process: the client is replaced).
VIZIER_HOST = "vizier.example.invalid"


@pytest.fixture
def precision() -> PrecisionConfig:
    return PrecisionConfig.double()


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


# The conventions a pygdsm template must state (row 73). These are pygdsm's
# own choices, so the maps are the ones these tests were written against.
HASLAM_STATED = {"haslam_spectral_index": -2.6, "cmb_brightness": "thermodynamic"}
LFSM_STATED = {"cmb_brightness": "thermodynamic"}
STATED_CONVENTIONS = {"haslam": HASLAM_STATED, "lfsm": LFSM_STATED}

# The bright-catalogue floor is required, and beside haslam so is the range of
# spectral indices it has to allow for (row 75). Tests that exercise neither
# state the highest floor that holds every alpha = -0.7 source haslam lacks:
# its 2 Jy at 408 MHz scaled to gleam's 200 MHz. The recorded GLEAM answer ends
# at 3.0 Jy, so a range realistic for a run (up to about +2) cannot be replayed.
TILING_FLOOR_JY = scale_flux_power_law(2.0, 408e6, 200e6)
TILING_INDEX_RANGE = (-0.7, -0.7)


def test_recipe_defaults_reference_named_constants():
    sig = inspect.signature(realistic_foreground_sky)
    # The bright catalogue's flux floor is its flux_limit: required (row 74).
    assert (
        sig.parameters["bright_catalog_flux_min_jy"].default is inspect.Parameter.empty
    )
    assert (
        sig.parameters["confusion_spectral_index_dist"].default
        == DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST
    )


def test_config_and_recipe_defaults_agree():
    config = RealisticForegroundSourceConfig(
        kind="realistic_foreground",
        diffuse="haslam",
        diffuse_kwargs={"output_frame": "icrs", **HASLAM_STATED},
        bright_catalogs="gleam",
        bright_catalog_kwargs={"vizier_host": VIZIER_HOST, **stated("gleam_egc")},
        bright_catalog_flux_min_jy=TILING_FLOOR_JY,
        bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
    )
    assert config.bright_catalog_flux_min_jy == TILING_FLOOR_JY
    assert config.confusion_spectral_index_dist == DEFAULT_CONFUSION_SPECTRAL_INDEX_DIST
    with pytest.raises(ValueError, match="bright_catalog_flux_min_jy"):
        RealisticForegroundSourceConfig(
            kind="realistic_foreground",
            bright_catalog_kwargs={"vizier_host": VIZIER_HOST, **stated("gleam_egc")},
        )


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


#: The ``test_sources`` keyword ``_catalog_kwargs`` sets to 200 MHz.
(_REFERENCE_KWARG,) = [k for k in _catalog_kwargs() if k.startswith("reference")]


class TestRecipeHappyPath:
    def test_haslam_plus_test_sources_region_is_partial_sky(
        self, precision, fake_pygdsm
    ):
        sky = realistic_foreground_sky(
            diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
            diffuse="haslam",
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(),
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
            frequencies=np.array([150e6, 160e6]),
            nside=32,
            region=SkyRegion.sky_circle(180.0, -30.0, 10.0),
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
            "diffuse_kwargs": {**HASLAM_STATED, "output_frame": "icrs"},
            "bright_catalogs": "test_sources",
            "bright_catalog_kwargs": _catalog_kwargs(seed=3),
            "bright_catalog_flux_min_jy": TILING_FLOOR_JY,
            "bright_catalog_spectral_index_range": TILING_INDEX_RANGE,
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
                diffuse_kwargs={"output_frame": "icrs"},
                diffuse="gsm2016",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(seed=5),
                bright_catalog_flux_min_jy=3.5,
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
            )


class TestThresholdChain:
    def test_catalog_floor_above_scaled_haslam_cut_raises(self, precision, fake_pygdsm):
        """Row 75: a floor below the scaled cut (2 Jy, which this test refused)
        only loads more; the sources the map still holds are cut."""
        with pytest.raises(ValueError, match="Threshold-chain violation"):
            realistic_foreground_sky(
                diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
                diffuse="haslam",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(seed=7),
                bright_catalog_flux_min_jy=3.5,
                bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
            )

    def test_confusion_requires_fully_subtracted_diffuse(self, precision, fake_pygdsm):
        with pytest.raises(ValueError, match="source_subtraction=ALL"):
            realistic_foreground_sky(
                diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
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
                "bright_catalog_flux_min_jy": 0.9,
                "bright_catalog_spectral_index_range": [-2.5, 1.1],
                "nside": 128,
                "diffuse_kwargs": {**HASLAM_STATED, "output_frame": "galactic"},
                "bright_catalog_kwargs": {
                    "vizier_host": VIZIER_HOST,
                    **stated("gleam_egc"),
                },
            }
        )
        assert spec.kind == "realistic_foreground"
        assert spec.declared_healpix_frame() == "galactic"
        assert spec.bright_catalog_flux_min_jy == pytest.approx(0.9)
        assert spec.bright_catalog_spectral_index_range == (-2.5, 1.1)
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
            # A Quantity's numbers in its native unit.
            self.value = data

        def to(self, *_args, **_kwargs):
            return self._data

    class _Sky:
        def __init__(self, nside, preset_strings):
            self._npix = hp.nside2npix(nside)

        def get_emission(self, _freq):
            return _Emission(np.full((3, self._npix), 10.0))

    # The presets table the loader reads the native NSIDE from.
    sky_module = types.ModuleType("pysm3.sky")
    sky_module.PRESET_MODELS = {"s1": {"max_nside": 16}, "c1": {"max_nside": 16}}

    pysm3 = types.ModuleType("pysm3")
    pysm3.Sky = _Sky
    pysm3.units = units
    pysm3.sky = sky_module
    monkeypatch.setitem(sys.modules, "pysm3", pysm3)
    monkeypatch.setitem(sys.modules, "pysm3.units", units)
    monkeypatch.setitem(sys.modules, "pysm3.sky", sky_module)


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
        assert scaled <= TILING_FLOOR_JY

    def test_default_floor_passes_threshold_chain_at_200_mhz(
        self, precision, fake_pygdsm
    ):
        sky = realistic_foreground_sky(
            diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(reference_frequency_hz=200e6),
            frequencies=np.array([150e6]),
            nside=16,
            precision=precision,
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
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
                diffuse_kwargs={"output_frame": "icrs"},
                diffuse="pysm3",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(),
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
                bright_catalog_flux_min_jy=TILING_FLOOR_JY,
                bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
            )

    def test_pysm3_with_declared_provenance_builds(self, precision, fake_pysm3):
        sky = realistic_foreground_sky(
            diffuse="pysm3",
            diffuse_kwargs={
                "output_frame": "icrs",
                "provenance": _smooth_template_provenance(),
            },
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(),
            frequencies=np.array([150e6]),
            nside=16,
            precision=precision,
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
        )
        assert sky.healpix is not None

    def test_pysm3_include_cmb_rejected_naming_the_missing_monopole(
        self, precision, fake_pysm3
    ):
        with pytest.raises(ValueError, match="PySM3 has no CMB monopole"):
            realistic_foreground_sky(
                diffuse_kwargs={"output_frame": "icrs"},
                diffuse="pysm3",
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(),
                frequencies=np.array([150e6]),
                nside=16,
                include_cmb=True,
                precision=precision,
                bright_catalog_flux_min_jy=TILING_FLOOR_JY,
                bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
            )

    def test_multiple_bright_catalogs_rejected(self, precision):
        with pytest.raises(ValueError, match="exactly one bright catalog"):
            realistic_foreground_sky(
                diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
                bright_catalogs=["gleam", "nvss"],
                frequencies=np.array([150e6]),
                precision=precision,
                bright_catalog_flux_min_jy=TILING_FLOOR_JY,
                bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
            )

    def test_unknown_confusion_preset_rejected_before_loading(self, precision):
        # No fake loaders installed: the preset must fail before any load.
        with pytest.raises(KeyError, match="no_such_preset"):
            realistic_foreground_sky(
                diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
                confusion_flux_range_jy=(0.1, 3.3),
                confusion_dn_ds="no_such_preset",
                frequencies=np.array([150e6]),
                precision=precision,
                bright_catalog_kwargs={
                    "vizier_host": VIZIER_HOST,
                    **stated("gleam_egc"),
                },
                bright_catalog_flux_min_jy=TILING_FLOOR_JY,
                bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
            )

    def test_confusion_preset_frequency_mismatch_rejected(self, precision, fake_pygdsm):
        with pytest.raises(ValueError, match="calibrated at 154.000 MHz"):
            realistic_foreground_sky(
                diffuse="haslam",
                diffuse_kwargs={
                    **HASLAM_STATED,
                    "output_frame": "icrs",
                    "provenance": _smooth_template_provenance(),
                },
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(reference_frequency_hz=200e6),
                confusion_flux_range_jy=(1.0, 3.3),
                frequencies=np.array([150e6]),
                nside=16,
                precision=precision,
                bright_catalog_flux_min_jy=3.3,  # smooth template: the floor only has to meet the confusion band's 3.3 Jy end
            )

    def test_confusion_at_matching_preset_frequency_builds(
        self, precision, fake_pygdsm
    ):
        sky = realistic_foreground_sky(
            diffuse="haslam",
            diffuse_kwargs={
                **HASLAM_STATED,
                "output_frame": "icrs",
                "provenance": _smooth_template_provenance(),
            },
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(reference_frequency_hz=154e6),
            confusion_flux_range_jy=(1.0, 3.3),
            frequencies=np.array([150e6]),
            nside=16,
            region=SkyRegion.sky_circle(180.0, -30.0, 10.0),
            seed=1,
            precision=precision,
            bright_catalog_flux_min_jy=3.3,  # smooth template: the floor only has to meet the confusion band's 3.3 Jy end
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


def _requests_of(name: str) -> list[str]:
    """The catalogue requests a recipe load of ``name`` makes: its query, then,
    for a catalogue with an ``all`` selection, its selection report's (row 75;
    the recipe states the former selection, never ``all``)."""
    from radiosim.core.sky.registry import VIZIER_POINT_CATALOGS

    entry = VIZIER_POINT_CATALOGS.get(name)
    reported = entry is not None and "all" in entry.row_selections
    return [name] * (2 if reported else 1)


def _recipe_module() -> Any:
    return importlib.import_module("radiosim.core.sky.recipes.realistic_foreground")


def _with_vizier_host(name: str, extra: Any) -> Any:
    """``extra`` with ``vizier_host`` added when ``name`` is a VizieR loader
    (one that maps the setting), as every VizieR load must state it, and with
    the catalogue's former conventions (:func:`stated`) when ``name`` loads a
    catalogue, as every catalogue load must state them."""
    from radiosim.core.sky.loaders.vizier.conventions import (
        catalogue_entry_for_kind,
    )
    from radiosim.core.sky.registry import (
        RACS_CATALOGS,
        VIZIER_POINT_CATALOGS,
        loader_registry,
    )

    try:
        fields = loader_registry.definition(name).config_fields
    except (KeyError, ValueError):
        return extra
    if extra is not None and not isinstance(extra, dict):
        return extra
    added: dict[str, Any] = {}
    if "vizier_host" in fields.values():
        added["vizier_host"] = VIZIER_HOST
    entry = catalogue_entry_for_kind(name, extra or {})
    for key, candidate in [
        *VIZIER_POINT_CATALOGS.items(),
        *((f"racs_{band}", e) for band, e in RACS_CATALOGS.items()),
    ]:
        if candidate is entry:
            added.update(stated(key))
            if former_selection(key) is not None:
                added["row_selection"] = former_selection(key)
    if not added:
        return extra
    return {**added, **(extra or {})}


def _load_bright_catalog(name: str, **kwargs: Any) -> Any:
    """The recipe's private bright-catalog dispatcher."""
    load: Callable[..., Any] = _recipe_module()._load_bright_catalog
    kwargs["extra_kwargs"] = _with_vizier_host(name, kwargs.get("extra_kwargs"))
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


def _superset_rows_at(floor_jy: float) -> _Rows:
    """The bright layer of a whole-sky load at ``floor_jy`` beside haslam, read
    from the text of the 3.0 Jy superset answer. The loader asks for ``Fpwide
    >= floor * (1 - 2**-21)`` to 9 decimals (3.3 Jy gave the recorded
    ``>=3.299998426``) and the server keeps the rows at or above that cut
    rounded to 6 decimals (see
    ``tests/fixtures/realistic_foreground_answers.py``); the recipe then keeps
    the rows haslam lacks (row 75: 1,524 of 1,749 at 3.2944 Jy)."""
    from decimal import Decimal

    cut = Decimal(f"{floor_jy * (1 - 2**-21):.6f}")
    return _lacked_by_haslam(
        [
            row
            for row in gleam_answers.answer_rows(gleam_answers.SUPERSET)
            if Decimal(gleam_answers.row_cells(row)[2]) >= cut
        ]
    )


def _lacked_by_haslam(rows: list[bytes]) -> _Rows:
    """The rows haslam lacks, from their text: ``Fpwide`` carried from GLEAM's
    200 MHz to 408 MHz with the row's own ``alpha`` (-0.8, the index these
    tests state, where the cell is blank) reaches 2 Jy there (row 75). No row
    of the recording is within a relative 1e-5 of the cut."""
    out: _Rows = []
    for row in rows:
        ra, dec, flux, alpha = gleam_answers.row_cells(row)
        index = float(alpha) if alpha.strip() else -0.8
        at_408 = float(flux) * math.exp(index * math.log(408.0 / 200.0))
        assert abs(at_408 / 2.0 - 1.0) > 1e-5
        if at_408 >= 2.0:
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

    def test_replay_rounds_the_cut_as_the_server_does(
        self, gleam_replay: _Replay
    ) -> None:
        """The CfA mirror's answers of 2026-12-02: 0.499 of a unit above a
        printed value keeps the row and 0.501 drops it; a tie above an even
        digit keeps it; a tie above an odd digit (3.759209 is kept, 5.164565
        dropped) follows no known rule and is refused."""

        def keeps(value: str, cut: str) -> bool:
            double = gleam_replay(["RAJ2000", "DEJ2000", "Fpwide", "alpha"], -1)
            double.column_filters = {"Fpwide": f">={cut}"}
            content = double.get_catalogs_async(gleam_answers.GLEAM_TABLE).content
            rows = re.findall(rb"<TR>.*?</TR>\n", content, flags=re.S)
            return value in {gleam_answers.row_cells(row)[2] for row in rows}

        for value in ("6.258702", "6.754695"):
            assert keeps(value, f"{value}499")
            assert not keeps(value, f"{value}501")
        assert keeps("6.258702", "6.2587025")
        for value in ("3.759209", "5.164565"):
            with pytest.raises(AssertionError, match=f"{value} Jy row"):
                _ = keeps(value, f"{value}5")

    def test_recipe_builds_with_only_its_required_choices(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
    ) -> None:
        """No keyword beyond the required ones (frequencies, precision, the
        VizieR host and the diffuse map's output frame). Parent of fix 18: the
        loader's full-catalogue ValueError."""
        sky = realistic_foreground_sky(
            diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
            frequencies=np.array([150e6]),
            precision=precision,
            bright_catalog_kwargs={"vizier_host": VIZIER_HOST, **stated("gleam_egc")},
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
        )

        assert sky.healpix is not None and sky.healpix.nside == 128
        assert sky.provenance.sky_coverage is SkyCoverage.FULL_SKY
        (request,) = gleam_replay.requests
        recorded = _recorded_request(gleam_answers.WHOLE_SKY)
        assert request["method"] == "get_catalogs" and request["center"] is None
        assert request["filters"].keys() == recorded["filters"].keys()
        sent = float(request["filters"]["Fpwide"].removeprefix(">="))
        assert sent == pytest.approx(TILING_FLOOR_JY * (1 - 2**-21), abs=1e-9)
        assert request["row_limit"] == recorded["row_limit"] == -1
        _assert_rows(
            _bright_rows(recipe_components), _superset_rows_at(TILING_FLOOR_JY)
        )

    def test_registered_name_builds_with_only_its_required_choices(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
    ) -> None:
        from radiosim.core.sky.registry import loader_registry

        # Every default but the settings that have none: the VizieR host, the
        # catalogue's conventions, its flux floor, the diffuse map's frame and
        # the Haslam template's index and CMB form.
        loader = loader_registry.resolve_callable("realistic_foreground")
        sky: SkyModel = loader(
            frequencies=np.array([150e6]),
            diffuse_kwargs={"output_frame": "icrs", **HASLAM_STATED},
            precision=precision,
            bright_catalog_kwargs={"vizier_host": VIZIER_HOST, **stated("gleam_egc")},
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
        )

        assert sky.healpix is not None
        _assert_rows(
            _bright_rows(recipe_components), _superset_rows_at(TILING_FLOOR_JY)
        )

    def test_yaml_source_with_only_its_required_choices_builds(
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
                    "height_m": 1051.69,
                },
                "default_diameter_m": 14.0,
            },
            "obs_time": {
                "start_time": "2026-01-01T00:00:00",
                "duration_seconds": 60.0,
                "time_step_seconds": 60.0,
                "exposure_rule": "full_cadence",
            },
            "obs_frequency": {
                "mode": "grid",
                "starting_frequency": 150.0,
                "frequency_interval": 1.0,
                "frequency_bandwidth": 1.0,
                "channel_width": 1.0,
                "frequency_unit": "MHz",
            },
            "sky_model": {
                "sources": [
                    {
                        "kind": "realistic_foreground",
                        "diffuse_kwargs": {"output_frame": "icrs", **HASLAM_STATED},
                        "bright_catalog_kwargs": {
                            "vizier_host": VIZIER_HOST,
                            **stated("gleam_egc"),
                        },
                        "bright_catalog_flux_min_jy": TILING_FLOOR_JY,
                        "bright_catalog_spectral_index_range": TILING_INDEX_RANGE,
                    }
                ]
            },
            "visibility": visibility_section("healpix_map"),
            "execution": {"sky_loading": {"executor": "thread", "max_workers": 1}},
            "workflow": {"output_dir": str(tmp_path), "save_results": False},
        }
        _ = Simulator.from_mapping(data, base_dir=tmp_path).setup()

        assert len(gleam_replay.requests) == 1
        _assert_rows(
            _bright_rows(recipe_components), _superset_rows_at(TILING_FLOOR_JY)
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
            diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
            frequencies=frequencies,
            nside=16,
            precision=precision,
            bright_catalog_kwargs={"vizier_host": VIZIER_HOST, **stated("gleam_egc")},
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
        )
        explicit = realistic_foreground_sky(
            diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
            frequencies=frequencies,
            nside=16,
            bright_catalog_kwargs={
                "allow_full_catalog": True,
                "vizier_host": VIZIER_HOST,
                **stated("gleam_egc"),
            },
            precision=precision,
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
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
                diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
                frequencies=np.array([150e6]),
                nside=16,
                bright_catalog_kwargs={
                    "allow_full_catalog": False,
                    "vizier_host": VIZIER_HOST,
                    **stated("gleam_egc"),
                },
                precision=precision,
                bright_catalog_flux_min_jy=TILING_FLOOR_JY,
                bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
            )
        assert gleam_replay.requests == []

    def test_a_max_rows_the_answer_reaches_is_refused_without_the_opt_in(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        gleam_loader_calls: list[dict[str, Any]],
    ) -> None:
        # The answer stops at the 50 rows asked for, so the catalogue declares
        # no completeness band (queue row 120): the combination with a diffuse
        # map subtracted above the floor can no longer be verified disjoint.
        with pytest.raises(ValueError, match="completeness metadata is incomplete"):
            _ = realistic_foreground_sky(
                diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
                frequencies=np.array([150e6]),
                nside=16,
                bright_catalog_kwargs={
                    "max_rows": 50,
                    "vizier_host": VIZIER_HOST,
                    **stated("gleam_egc"),
                },
                precision=precision,
                bright_catalog_flux_min_jy=TILING_FLOOR_JY,
                bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
            )
        (call,) = gleam_loader_calls
        assert call["max_rows"] == 50 and call["allow_full_catalog"] is False
        (request,) = gleam_replay.requests
        assert request["row_limit"] == 50

    def test_a_max_rows_the_answer_does_not_reach_loads_every_row(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
        gleam_loader_calls: list[dict[str, Any]],
    ) -> None:
        """A limit above the 1,745 rows of the recorded whole-sky answer keeps
        the band, so the recipe builds with every row of that answer that
        haslam lacks."""
        _ = realistic_foreground_sky(
            diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
            frequencies=np.array([150e6]),
            nside=16,
            bright_catalog_kwargs={
                "max_rows": 100_000,
                "vizier_host": VIZIER_HOST,
                **stated("gleam_egc"),
            },
            precision=precision,
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
        )
        (call,) = gleam_loader_calls
        assert call["max_rows"] == 100_000 and call["allow_full_catalog"] is False
        (request,) = gleam_replay.requests
        assert request["row_limit"] == 100_000
        _assert_rows(
            _bright_rows(recipe_components), _superset_rows_at(TILING_FLOOR_JY)
        )

    def test_a_region_restricts_the_load_without_the_opt_in(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
        gleam_loader_calls: list[dict[str, Any]],
    ) -> None:
        # The recorded cone answer is at 3.3 Jy: declare the template cut at
        # 3.3 Jy at gleam's 200 MHz so that floor tiles (row 49).
        sky = realistic_foreground_sky(
            diffuse_kwargs={
                **HASLAM_STATED,
                "output_frame": "icrs",
                **_tiled("gleam", 3.3),
            },
            frequencies=np.array([150e6]),
            nside=16,
            region=SkyRegion.sky_circle(180.0, -30.0, 10.0),
            precision=precision,
            bright_catalog_kwargs={"vizier_host": VIZIER_HOST, **stated("gleam_egc")},
            bright_catalog_flux_min_jy=3.3,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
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

    def test_the_logged_floor_is_the_one_sent(
        self,
        precision: PrecisionConfig,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An explicit ``flux_limit`` replaces the 3.3 Jy argument, in the call
        and so in the log line."""
        import logging

        with caplog.at_level(logging.INFO):
            got = self._call(
                monkeypatch, precision, _guarded_loader, extra={"flux_limit": 10.0}
            )
        assert got["flux_limit"] == 10.0
        (record,) = [r for r in caplog.records if "whole sky" in r.getMessage()]
        assert "at or above 10 Jy" in record.getMessage()
        assert "3.3" not in record.getMessage()

    @pytest.mark.parametrize(
        ("region", "extra"),
        [
            ("cone", None),
            (None, {"max_rows": 7}),
            (None, {"allow_full_catalog": False}),
            (None, {"allow_full_catalog": True}),
            (None, {"region": "box"}),
        ],
        ids=["region", "max_rows", "explicit-false", "explicit-true", "catalog-region"],
    )
    def test_nothing_is_logged_without_the_opt_in(
        self,
        precision: PrecisionConfig,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        region: object,
        extra: dict[str, object] | None,
    ) -> None:
        import logging

        with caplog.at_level(logging.DEBUG):
            _ = self._call(
                monkeypatch, precision, _guarded_loader, region=region, extra=extra
            )
        assert [r.getMessage() for r in caplog.records] == []


# ---------------------------------------------------------------------------
# Checks that need no data run before any request
# ---------------------------------------------------------------------------


class _Requests:
    """What a recipe call asked for: pygdsm probes and constructions, and
    catalog table fetches (each answered with no row)."""

    def __init__(self) -> None:
        self.diffuse: list[str] = []
        self.catalog: list[str] = []


@pytest.fixture
def requests_made(monkeypatch: pytest.MonkeyPatch) -> _Requests:
    diffuse_mod = importlib.import_module("radiosim.core.sky.loaders.diffuse")
    vizier_core = importlib.import_module("radiosim.core.sky.loaders.vizier.core")
    made = _Requests()

    class _FakePyGDSM:
        # GSM2016's PCA inputs, which the loader sums itself: frequencies
        # (GHz), log scaling, six spectra; six NESTED maps of 10 K.
        spec_nf = np.vstack([np.geomspace(0.01, 5000.0, 10), np.ones((7, 10))])
        map_ni = np.full((6, hp.nside2npix(32)), 10.0 / 6.0)
        interpolation_method = "pchip"

        def __init__(self, **_kwargs: object) -> None:
            made.diffuse.append("pygdsm")

        def generate(self, _freq: float) -> np.ndarray:
            return np.full(hp.nside2npix(32), 10.0, dtype=np.float64)

    def probe(service: str, *_args: object, **_kwargs: object) -> None:
        made.diffuse.append(f"probe {service}")

    def model_class(_path: str) -> type:
        return _FakePyGDSM

    def fetch(**kwargs: Any) -> None:
        made.catalog.append(kwargs["catalog_key"])

    monkeypatch.setattr(diffuse_mod, "require_service", probe)
    monkeypatch.setattr(diffuse_mod, "_resolve_model_class", model_class)
    monkeypatch.setattr(vizier_core, "_fetch_vizier_catalog", fetch)
    return made


def loader_registry_name(name: str) -> str:
    from radiosim.core.sky.registry import loader_registry

    return loader_registry.resolve_name(name)


def _recipe(**kwargs: Any) -> SkyModel:
    call: dict[str, Any] = {
        "frequencies": np.array([150e6]),
        "nside": 16,
        "precision": PrecisionConfig.double(),
        "bright_catalog_flux_min_jy": TILING_FLOOR_JY,
        **kwargs,
    }
    if loader_registry_name(call.get("diffuse", "haslam")) in ("diffuse_sky", "pysm3"):
        call["diffuse_kwargs"] = {
            "output_frame": "icrs",
            **STATED_CONVENTIONS.get(call.get("diffuse", "haslam"), {}),
            **(call.get("diffuse_kwargs") or {}),
        }
    declared = (call.get("diffuse_kwargs") or {}).get("provenance")
    if (
        declared is None
        or declared.source_subtraction is not SourceSubtractionStatus.ALL
    ):
        call.setdefault("bright_catalog_spectral_index_range", TILING_INDEX_RANGE)
    bright = call.get("bright_catalogs", "gleam")
    if isinstance(bright, str):
        call["bright_catalog_kwargs"] = _with_vizier_host(
            bright, call.get("bright_catalog_kwargs")
        )
    return realistic_foreground_sky(**call)


def _haslam_cut_jy(freq_mhz: float) -> float:
    """The haslam template's 2 Jy cut at 408 MHz, scaled with alpha = -0.7."""
    return 2.0 * (freq_mhz / 408.0) ** -0.7


_CONE = SkyRegion.sky_circle(180.0, -30.0, 10.0)

# Survey frequencies (MHz) of each catalogue's flux limit, as published.
_CATALOG_FREQ_MHZ: list[tuple[str, dict[str, Any], float]] = [
    ("gleam", {}, 200.0),
    ("gleam", {"catalog": "gleam_x_dr2"}, 200.0),
    ("gleam_gal", {}, 200.0),
    ("vlssr", {}, 73.8),
    ("tgss", {}, 150.0),
    ("sumss", {}, 843.0),
    ("nvss", {}, 1400.0),
    ("3c", {}, 178.0),
    ("vlass", {}, 3000.0),
    ("lotss", {}, 144.0),
    ("lotss", {"release": "dr1"}, 144.0),
    ("mals_dr1", {}, 1006.0),
    ("mals_dr1", {"row_selection": "spw9"}, 1380.9),
]


class TestChecksBeforeAnyRequest:
    @pytest.mark.parametrize("floor", [3.2944, 3.5, 50.0])
    def test_a_floor_above_the_diffuse_cut_requests_nothing(
        self, requests_made: _Requests, floor: float
    ) -> None:
        """Row 75 turned the rule round: 3.29, 3.0, 0.5 and 0.0 Jy, refused
        here before, only load sources the recipe then cuts."""
        with pytest.raises(ValueError, match="Threshold-chain violation"):
            _ = _recipe(bright_catalog_flux_min_jy=floor)
        assert requests_made.diffuse == [] and requests_made.catalog == []

    @pytest.mark.parametrize(
        ("name", "extra", "freq_mhz"),
        _CATALOG_FREQ_MHZ,
        ids=[f"{n}-{'-'.join(e.values())}" for n, e, _ in _CATALOG_FREQ_MHZ],
    )
    def test_each_catalog_is_checked_at_its_own_frequency(
        self,
        requests_made: _Requests,
        name: str,
        extra: dict[str, Any],
        freq_mhz: float,
    ) -> None:
        """One part in 1e6 above the scaled cut raises with no request, a gap;
        the cut itself and (row 75) one part in 1e6 below it go on to load (in
        a region, so no catalogue is refused for its shapes)."""
        cut = _haslam_cut_jy(freq_mhz)
        options: dict[str, Any] = {
            "bright_catalogs": name,
            "bright_catalog_kwargs": extra,
            "region": _CONE,
        }
        with pytest.raises(
            ValueError,
            match=f"{freq_mhz:.1f} MHz reference.*missing from the catalog",
        ):
            _ = _recipe(bright_catalog_flux_min_jy=cut * (1 + 1e-6), **options)
        assert requests_made.diffuse == [] and requests_made.catalog == []

        for floor in (cut, cut * (1 - 1e-6)):
            requests_made.catalog.clear()
            _ = _recipe(bright_catalog_flux_min_jy=floor, **options)
            assert requests_made.catalog == _requests_of(requests_made.catalog[0])

    @pytest.mark.parametrize(
        ("band", "freq_mhz"), [("low", 887.5), ("mid", 1367.5), ("high", 1655.5)]
    )
    def test_racs_is_checked_at_its_band_frequency(
        self,
        requests_made: _Requests,
        monkeypatch: pytest.MonkeyPatch,
        band: str,
        freq_mhz: float,
    ) -> None:
        racs = importlib.import_module("radiosim.core.sky.loaders.vizier.racs")

        class _Asked(Exception):
            pass

        def ask(*_args: object, **_kwargs: object) -> None:
            raise _Asked

        monkeypatch.setattr(racs, "require_service", ask)
        cut = _haslam_cut_jy(freq_mhz)
        options: dict[str, Any] = {
            "bright_catalogs": "racs",
            "bright_catalog_kwargs": {"band": band},
        }
        with pytest.raises(
            ValueError,
            match=f"{freq_mhz:.1f} MHz reference.*missing from the catalog",
        ):
            _ = _recipe(bright_catalog_flux_min_jy=cut * (1 + 1e-6), **options)
        assert requests_made.diffuse == []
        for floor in (cut, cut * (1 - 1e-6)):
            with pytest.raises(_Asked):
                _ = _recipe(bright_catalog_flux_min_jy=floor, **options)

    def test_a_catalog_of_two_parts_is_refused_only_above_both_cuts(
        self, requests_made: _Requests
    ) -> None:
        """WENSS: the limit is at the polar part's 352 MHz if a polar row loads
        and at the main part's 325 MHz otherwise. A floor above both scaled
        cuts is refused with no request; one between them fits the main part
        only, and is refused once the loaded row (the spy's is polar) says
        352 MHz."""
        main, polar = _haslam_cut_jy(325.0), _haslam_cut_jy(352.0)
        with pytest.raises(ValueError, match="325.0 MHz reference"):
            _ = _recipe(
                bright_catalogs="wenss", bright_catalog_flux_min_jy=main * (1 + 1e-6)
            )
        assert requests_made.diffuse == [] and requests_made.catalog == []
        with pytest.raises(ValueError, match="352.0 MHz reference"):
            _ = _recipe(
                bright_catalogs="wenss", bright_catalog_flux_min_jy=(main + polar) / 2
            )
        assert requests_made.catalog == _requests_of("wenss")
        requests_made.catalog.clear()
        _ = _recipe(bright_catalogs="wenss", bright_catalog_flux_min_jy=polar)
        assert requests_made.catalog == _requests_of("wenss")

    @pytest.mark.parametrize(
        ("band", "preset", "message"),
        [
            ((3.0, 1.0), "franzen2019_gleam_154mhz", "0 < s_min < s_max"),
            ((0.0, 3.3), "franzen2019_gleam_154mhz", "0 < s_min < s_max"),
            ((1.0, 4.0), "franzen2019_gleam_154mhz", "confusion band reaches"),
            ((1.0, 3.0), "franzen2019_gleam_154mhz", "only reaches"),
            ((1.0, 3.3), "franzen2019_gleam_154mhz", "calibrated at 154.000 MHz"),
        ],
    )
    def test_a_confusion_band_that_must_fail_requests_nothing(
        self,
        requests_made: _Requests,
        band: tuple[float, float],
        preset: str,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _ = _recipe(
                diffuse_kwargs={"provenance": _smooth_template_provenance()},
                confusion_flux_range_jy=band,
                confusion_dn_ds=preset,
                # Smooth template: the floor only meets the band's end.
                bright_catalog_flux_min_jy=3.3,
            )
        assert requests_made.diffuse == [] and requests_made.catalog == []

    @pytest.mark.parametrize(
        ("catalog", "catalog_kwargs", "where"),
        [
            ("gleam", None, " at 200.0 MHz"),
            (
                "wenss",
                None,
                " at the catalog's reference frequency (325.0 or 352.0 MHz)",
            ),
            (
                "test_sources",
                _catalog_kwargs(),
                " at the catalog's reference frequency (not known before the "
                "catalog is loaded)",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("band", "message"),
        [
            ((1.0, 4.0), "confusion band reaches 4 Jy"),
            ((1.0, 3.0), "only reaches 3 Jy"),
        ],
    )
    def test_a_confusion_band_message_names_the_frequencies(
        self,
        requests_made: _Requests,
        catalog: str,
        catalog_kwargs: dict[str, Any] | None,
        where: str,
        band: tuple[float, float],
        message: str,
    ) -> None:
        """Parent: with no single declared frequency the message named none."""
        with pytest.raises(ValueError, match="Threshold-chain") as refused:
            _ = _recipe(
                bright_catalogs=catalog,
                bright_catalog_kwargs=catalog_kwargs,
                diffuse_kwargs={"provenance": _smooth_template_provenance()},
                confusion_flux_range_jy=band,
            )
        assert f"{message}{where}" in str(refused.value)
        assert requests_made.diffuse == [] and requests_made.catalog == []

    @pytest.mark.parametrize("diffuse", ["gsm2008", "gsm2016", "lfsm"])
    def test_an_unsubtracted_template_requests_nothing(
        self, requests_made: _Requests, diffuse: str
    ) -> None:
        with pytest.raises(ValueError, match="only accepts pre-subtracted diffuse"):
            _ = _recipe(diffuse=diffuse)
        assert requests_made.diffuse == []

    @pytest.mark.parametrize("model", ["gsm2008", "gsm2016", "lfsm", "haslam"])
    def test_the_declared_subtraction_is_the_loaded_one(
        self, requests_made: _Requests, model: str
    ) -> None:
        from radiosim.core.sky.loaders.diffuse import (
            declared_diffuse_provenance,
            load_diffuse_sky,
        )

        declared = declared_diffuse_provenance(model.upper())
        assert requests_made.diffuse == []
        loaded = load_diffuse_sky(
            model=model,
            nside=16,
            frequencies=np.array([150e6]),
            output_frame="galactic",
            precision=PrecisionConfig.double(),
            **STATED_CONVENTIONS.get(model, {}),
        )
        assert declared is not None
        # The load also records its frame choice (and its stated conventions)
        # in the note.
        assert loaded.provenance.notes.startswith(f"{declared.notes}; ")
        assert loaded.provenance.notes.endswith(
            "output_frame=galactic, kept Galactic, averaged from working_nside=32"
        )
        assert declared.replace(monopole_k=10.0) == loaded.provenance.replace(
            monopole_k=10.0, notes=declared.notes
        )
        assert declared_diffuse_provenance("no_such_model") is None

    def test_an_undeclared_diffuse_is_checked_before_the_catalog(
        self, requests_made: _Requests, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A template whose subtraction only its load tells is loaded; the
        catalog is still not fetched."""

        def unknown(*_args: object) -> None:
            return None

        monkeypatch.setattr(_recipe_module(), "_declared_diffuse_provenance", unknown)
        with pytest.raises(ValueError, match="Threshold-chain violation"):
            _ = _recipe(bright_catalog_flux_min_jy=3.5)
        assert "pygdsm" in requests_made.diffuse
        assert requests_made.catalog == []

    @pytest.mark.parametrize(
        ("name", "brightest"),
        [("nvss", 858.4), ("sumss", 105.8), ("tgss", 9228.0), ("vlass", 10.05)],
    )
    def test_a_whole_sky_load_sure_to_hold_a_gaussian_requests_nothing(
        self, requests_made: _Requests, name: str, brightest: float
    ) -> None:
        """Parent: the table was downloaded, then refused by the rasterizer.
        ``brightest`` is just below the flux of the table's brightest row of
        nonzero width (VizieR, 2026-12-02)."""
        for floor in (4.5, brightest):
            with pytest.raises(ValueError, match=f"cannot use '{name}'"):
                _ = _recipe(
                    bright_catalogs=name,
                    bright_catalog_flux_min_jy=floor,
                    diffuse_kwargs=_tiled(name, floor),
                )
        with pytest.raises(ValueError, match=f"cannot use '{name}'"):
            _ = _recipe(
                bright_catalogs=name,
                bright_catalog_flux_min_jy=2e4,
                bright_catalog_kwargs={"flux_limit": 4.5},
                # A fully subtracted template leaves the recipe floor free, so
                # only the sent floor is checked (row 49).
                diffuse_kwargs={"provenance": _smooth_template_provenance()},
            )
        assert requests_made.diffuse == [] and requests_made.catalog == []

    @pytest.mark.parametrize("name", ["gleam", "nvss", "vlass"])
    @pytest.mark.parametrize("max_rows", [0, -1, True], ids=["0", "-1", "True"])
    def test_a_row_limit_the_loader_refuses_requests_nothing(
        self, requests_made: _Requests, name: str, max_rows: int
    ) -> None:
        """Parent: the diffuse map was requested, then the catalogue fetch
        raised (or, for 0 with ``nvss`` and ``vlass``, the whole-sky Gaussian
        refusal fired, since 0 reads as no limit there)."""
        with pytest.raises(ValueError, match="max_rows must be a positive integer"):
            _ = _recipe(
                bright_catalogs=name, bright_catalog_kwargs={"max_rows": max_rows}
            )
        assert requests_made.diffuse == [] and requests_made.catalog == []

    @pytest.mark.parametrize("name", ["gleam", "nvss"])
    def test_a_positive_row_limit_reaches_both_loads(
        self, requests_made: _Requests, name: str
    ) -> None:
        """The early refusal stops nothing else: the spy answers the catalogue
        with no row, so the sky is the diffuse map alone."""
        floor = _haslam_cut_jy(200.0 if name == "gleam" else 1400.0)
        _ = _recipe(
            bright_catalogs=name,
            bright_catalog_kwargs={"max_rows": 1},
            bright_catalog_flux_min_jy=floor,
        )
        assert requests_made.diffuse == ["probe pygdsm_data", "pygdsm"]
        assert requests_made.catalog == ["gleam_egc" if name == "gleam" else name]

    def test_the_refusal_bounds_are_the_loaded_fluxes(self) -> None:
        """Each bound is the flux the loader produces for the table's brightest
        row of nonzero width: the served mJy times 0.001 (read back through
        the loader from the CfA mirror on 2026-12-02). Parent: VLASS was
        10.054172, one ulp below the loaded 10.054172000000001."""
        bounds: dict[str, float] = _recipe_module()._BRIGHTEST_EXTENDED_ROW_JY
        assert bounds == {
            "nvss": 858423.0 * 0.001,
            "sumss": 105805.0 * 0.001,
            "tgss": 9228060.0 * 0.001,
            "vlass": 10054.172 * 0.001,
        }
        assert bounds["vlass"] == math.nextafter(10.054172, 11.0)

    @pytest.mark.parametrize(
        ("name", "loaded_jy"),
        [
            ("nvss", 858.423),
            ("sumss", 105.805),
            ("tgss", 9228.06),
            ("vlass", 10.054172000000001),
        ],
    )
    def test_the_refusal_ends_at_the_loaded_flux(
        self, requests_made: _Requests, name: str, loaded_jy: float
    ) -> None:
        """A floor at the row's loaded flux still loads that row, of nonzero
        width, so it is refused before any request; one ulp higher is let
        through. Parent: a floor equal to the bound downloaded the table, and
        VLASS's bound was one ulp low."""
        with pytest.raises(ValueError, match=f"cannot use '{name}'") as refused:
            _ = _recipe(
                bright_catalogs=name,
                bright_catalog_flux_min_jy=loaded_jy,
                diffuse_kwargs=_tiled(name, loaded_jy),
            )
        assert f"down to {loaded_jy!r} Jy" in str(refused.value)
        assert f"({loaded_jy!r} Jy)" in str(refused.value)
        assert requests_made.diffuse == [] and requests_made.catalog == []
        above = math.nextafter(loaded_jy, math.inf)
        _ = _recipe(
            bright_catalogs=name,
            bright_catalog_flux_min_jy=above,
            diffuse_kwargs=_tiled(name, above),
        )
        assert requests_made.catalog == _requests_of(name)

    def test_the_refusal_prints_floors_that_differ_differently(
        self, requests_made: _Requests
    ) -> None:
        """Parent: "down to 858.423 Jy ... brighter than that (858.423 Jy)"."""
        with pytest.raises(ValueError, match=r"down to 858\.4229 Jy.*\(858\.423 Jy\)"):
            _ = _recipe(
                bright_catalogs="nvss",
                bright_catalog_flux_min_jy=858.4229,
                diffuse_kwargs=_tiled("nvss", 858.4229),
            )

    @pytest.mark.parametrize(
        ("name", "floor"),
        [("nvss", 858.5), ("sumss", 105.9), ("tgss", 9229.0), ("vlass", 10.06)],
    )
    def test_a_whole_sky_load_above_every_gaussian_is_not_refused(
        self, requests_made: _Requests, name: str, floor: float
    ) -> None:
        """SUMSS still lists a 342 Jy row there, of zero width, which the
        recipe builds (checked live on 2026-12-02)."""
        _ = _recipe(
            bright_catalogs=name,
            bright_catalog_flux_min_jy=floor,
            diffuse_kwargs=_tiled(name, floor),
        )
        assert requests_made.catalog == _requests_of(name)

    @pytest.mark.parametrize("name", ["nvss", "sumss", "tgss", "vlass"])
    @pytest.mark.parametrize(
        "options",
        [
            {"region": _CONE},
            {"bright_catalog_kwargs": {"region": _CONE}},
            {"bright_catalog_kwargs": {"max_rows": 5}},
        ],
        ids=["region", "catalog-region", "max_rows"],
    )
    def test_a_load_that_may_hold_no_gaussian_is_not_refused(
        self, requests_made: _Requests, name: str, options: dict[str, Any]
    ) -> None:
        _ = _recipe(
            **{
                "bright_catalogs": name,
                "bright_catalog_flux_min_jy": 30.0,
                "diffuse_kwargs": _tiled(name, 30.0),
                **options,
            }
        )
        assert requests_made.catalog == _requests_of(name)

    def test_test_sources_without_flux_max_fails_before_the_diffuse_map(
        self, requests_made: _Requests
    ) -> None:
        """``test_sources`` does not apply the recipe's ``flux_min`` without a
        ``flux_max``. Parent: the diffuse map was requested first."""
        with pytest.raises(ValueError, match="test_sources"):
            _ = _recipe(
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(flux_max=None),
            )
        assert requests_made.diffuse == []

    def test_a_local_catalog_above_the_floor_fails_by_name(
        self, requests_made: _Requests
    ) -> None:
        """Loaded from 5 Jy at 200 MHz it lacks sources haslam lacks too. (Row
        75: one loaded from 1 Jy, refused here before, builds; see below.)"""
        with pytest.raises(
            ValueError,
            match=r"(?s)'test_sources' \(it declares the flux band 5 to 20 Jy.* 3\.29436 Jy "
            r"floor\) cannot be combined with diffuse 'haslam'.*coverage gap",
        ):
            _ = _recipe(
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(flux_min=5.0),
            )
        assert requests_made.diffuse == []

    @pytest.mark.parametrize(
        ("overrides", "options"),
        [
            ({"flux_min": 5.0}, {"mixed_model_policy": "allow"}),
            # Every source lies outside the catalogue's own region.
            ({"flux_min": 5.0, "region": SkyRegion.sky_circle(0.0, 80.0, 1.0)}, {}),
            ({"flux_min": 1.0}, {}),
        ],
        ids=["policy-allow", "no-source", "deeper-than-the-floor"],
    )
    def test_a_local_catalog_the_combination_accepts_is_not_refused(
        self,
        requests_made: _Requests,
        overrides: dict[str, Any],
        options: dict[str, Any],
    ) -> None:
        sky = _recipe(
            bright_catalogs="test_sources",
            bright_catalog_kwargs=_catalog_kwargs(**overrides),
            **options,
        )
        assert sky.healpix is not None
        assert "pygdsm" in requests_made.diffuse

    def test_a_local_catalog_at_a_high_frequency_fails_before_the_diffuse_map(
        self, requests_made: _Requests
    ) -> None:
        """Its frequency is only known from the loaded model (1400 MHz: the cut
        scales to 0.84 Jy). Row 75: 74 MHz, where it scales to 6.6 Jy and which
        this test refused, builds at this floor."""
        with pytest.raises(ValueError, match="1400.0 MHz reference"):
            _ = _recipe(
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(**{_REFERENCE_KWARG: 1.4e9}),
            )
        assert requests_made.diffuse == []


class TestRegionCoverage:
    @staticmethod
    def _cone_pixels(nside: int, ra: float, dec: float, radius: float) -> np.ndarray:
        """RING pixels whose centre is within the cone, by the dot product."""
        centres = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))))
        ra_r, dec_r = math.radians(ra), math.radians(dec)
        axis = np.array(
            [
                math.cos(dec_r) * math.cos(ra_r),
                math.cos(dec_r) * math.sin(ra_r),
                math.sin(dec_r),
            ]
        )
        return np.flatnonzero(axis @ centres >= math.cos(math.radians(radius)))

    @classmethod
    def _assert_union_of_layers(
        cls,
        sky: SkyModel,
        catalog_cone: tuple[float, float, float] | None,
        diffuse_pixels: np.ndarray,
    ) -> None:
        """The merge of the layers' footprints: GLEAM EGC's packaged survey
        footprint (cut to ``catalog_cone``, or whole) and the diffuse layer's
        pixels; not the recipe region alone."""
        from radiosim.core.sky.registry import load_catalog_footprint_asset

        gleam = load_catalog_footprint_asset("gleam_egc.npz")
        catalog = gleam.hpx_inds
        if catalog_cone is not None:
            catalog = np.intersect1d(
                catalog, cls._cone_pixels(gleam.nside, *catalog_cone)
            )
        expected = np.union1d(catalog, diffuse_pixels)
        provenance = sky.provenance
        assert provenance.sky_coverage is SkyCoverage.PARTIAL_SKY
        footprint = provenance.coverage_footprint
        assert footprint is not None and footprint.nside == gleam.nside
        np.testing.assert_array_equal(footprint.hpx_inds, expected)
        assert provenance.coverage_fraction == expected.size / hp.nside2npix(
            gleam.nside
        )

    def test_a_region_is_the_combined_coverage(
        self, precision: PrecisionConfig, fake_pygdsm: None, gleam_replay: _Replay
    ) -> None:
        """Parent: UNKNOWN, because GLEAM has no packaged survey footprint,
        although the diffuse layer fills the region and GLEAM lies inside it."""
        sky = _recipe(region=_CONE, precision=precision)
        provenance = sky.provenance
        assert provenance.sky_coverage is SkyCoverage.PARTIAL_SKY
        footprint = provenance.coverage_footprint
        assert footprint is not None and footprint.coordinate_frame == "icrs"
        expected = self._cone_pixels(footprint.nside, 180.0, -30.0, 10.0)
        np.testing.assert_array_equal(footprint.hpx_inds, expected)
        assert provenance.coverage_fraction == expected.size / hp.nside2npix(
            footprint.nside
        )
        assert provenance.monopole_k is None

    @pytest.mark.parametrize(
        ("options", "catalog_cone", "diffuse_cone"),
        [
            (
                {"bright_catalog_kwargs": {"region": _CONE}},
                (180.0, -30.0, 10.0),
                (60.0, -30.0, 12.0),
            ),
            (
                {"bright_catalog_kwargs": {"region": None, "allow_full_catalog": True}},
                None,
                (60.0, -30.0, 12.0),
            ),
            (
                {"diffuse_kwargs": {"region": SkyRegion.sky_circle(62.0, -30.0, 12.0)}},
                (60.0, -30.0, 12.0),
                (62.0, -30.0, 12.0),
            ),
            (
                {"diffuse_kwargs": {"region": SkyRegion.sky_circle(60.0, -30.0, 15.0)}},
                (60.0, -30.0, 12.0),
                (60.0, -30.0, 15.0),
            ),
        ],
        ids=[
            "other-catalog-region",
            "whole-catalog",
            "other-diffuse-region",
            "wider-diffuse-region",
        ],
    )
    def test_layers_of_different_regions_do_not_claim_one(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        options: dict[str, Any],
        catalog_cone: tuple[float, float, float] | None,
        diffuse_cone: tuple[float, float, float],
    ) -> None:
        """No layer's region is claimed for the whole sky: the coverage is the
        union of the layers' footprints (``UNKNOWN`` while GLEAM had no
        packaged survey footprint)."""
        region = SkyRegion.sky_circle(60.0, -30.0, 12.0)
        sky = _recipe(region=region, precision=precision, **options)
        self._assert_union_of_layers(
            sky, catalog_cone, self._cone_pixels(256, *diffuse_cone)
        )

    @pytest.mark.parametrize(
        "options",
        [
            {
                "bright_catalog_kwargs": {
                    "region": SkyRegion.sky_circle(180.0, -30.0, 10.0)
                }
            },
            {
                "bright_catalog_kwargs": {
                    "region": SkyRegion.sky_circle(540.0, -30.0, 10.0)
                }
            },
            {"diffuse_kwargs": {"region": _CONE}},
            {"diffuse_kwargs": {"region": SkyRegion.sky_circle(180.0, -30.0, 10.0)}},
            {
                "bright_catalog_kwargs": {
                    "region": SkyRegion.sky_circle(180.0, -30.0, 10.0)
                },
                "diffuse_kwargs": {"region": SkyRegion.sky_circle(180.0, -30.0, 10.0)},
            },
        ],
        ids=[
            "equal-catalog-region",
            "equal-catalog-region-ra-wrapped",
            "recipe-region-repeated-for-diffuse",
            "equal-diffuse-region",
            "equal-regions-for-both",
        ],
    )
    def test_the_same_region_given_again_is_the_recipe_region(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        options: dict[str, Any],
    ) -> None:
        """Parent (9f14c91): UNKNOWN. It tested the catalogue's region by
        identity and refused any ``region`` key in ``diffuse_kwargs``, although
        each of these loads every layer inside the same cone."""
        sky = _recipe(region=_CONE, precision=precision, **options)
        provenance = sky.provenance
        assert provenance.sky_coverage is SkyCoverage.PARTIAL_SKY
        footprint = provenance.coverage_footprint
        assert footprint is not None and footprint.coordinate_frame == "icrs"
        expected = self._cone_pixels(footprint.nside, 180.0, -30.0, 10.0)
        np.testing.assert_array_equal(footprint.hpx_inds, expected)
        assert provenance.coverage_fraction == expected.size / hp.nside2npix(
            footprint.nside
        )
        plain = _recipe(region=_CONE, precision=precision)
        assert sky.healpix is not None and plain.healpix is not None
        np.testing.assert_array_equal(sky.healpix.maps, plain.healpix.maps)

    @pytest.mark.parametrize(
        "region",
        [
            SkyRegion.sky_circle(180.0, -30.0, math.nextafter(10.0, 11.0)),
            SkyRegion.sky_circle(math.nextafter(180.0, 181.0), -30.0, 10.0),
            SkyRegion.coordinate_range(170.0, 190.0, -40.0, -20.0),
        ],
        ids=["radius-one-ulp-wider", "centre-one-ulp-east", "box"],
    )
    def test_a_region_of_other_numbers_is_another_region(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        region: SkyRegion,
    ) -> None:
        """Regions are compared by the numbers they are built from, exactly:
        the coverage is the union of the layers' footprints, not the region."""
        sky = _recipe(
            region=_CONE, diffuse_kwargs={"region": region}, precision=precision
        )
        self._assert_union_of_layers(
            sky, (180.0, -30.0, 10.0), region.footprint(nside=256).hpx_inds
        )

    def test_a_declared_diffuse_provenance_without_coverage_stays_unknown(
        self, precision: PrecisionConfig, fake_pygdsm: None, gleam_replay: _Replay
    ) -> None:
        """Documented limit: a template whose declared provenance names no
        coverage is not known to fill the region, so the union with GLEAM stays
        unknown. Declaring ``FULL_SKY`` makes it the region."""
        unknown = _smooth_template_provenance().replace(
            sky_coverage=SkyCoverage.UNKNOWN
        )
        sky = _recipe(
            region=_CONE, diffuse_kwargs={"provenance": unknown}, precision=precision
        )
        assert sky.provenance.sky_coverage is SkyCoverage.UNKNOWN
        full = _recipe(
            region=_CONE,
            diffuse_kwargs={"provenance": _smooth_template_provenance()},
            precision=precision,
        )
        assert full.provenance.sky_coverage is SkyCoverage.PARTIAL_SKY

    def test_a_declared_diffuse_footprint_smaller_than_the_region_is_kept(
        self, precision: PrecisionConfig, fake_pygdsm: None, gleam_replay: _Replay
    ) -> None:
        """A diffuse layer that does not fill the region is not taken to: the
        coverage is the union of its declared footprint with GLEAM's in the
        region."""
        inner = SkyRegion.sky_circle(180.0, -30.0, 5.0).footprint()
        smooth = _smooth_template_provenance().replace(
            sky_coverage=SkyCoverage.PARTIAL_SKY,
            coverage_fraction=inner.coverage_fraction,
            coverage_footprint=inner,
        )
        sky = _recipe(
            region=_CONE, diffuse_kwargs={"provenance": smooth}, precision=precision
        )
        self._assert_union_of_layers(sky, (180.0, -30.0, 10.0), inner.hpx_inds)


def test_yaml_bright_catalog_kwargs_accept_the_opt_in_switches() -> None:
    from radiosim.io.config import parse_sky_source_config

    spec = parse_sky_source_config(
        {
            "kind": "realistic_foreground",
            "diffuse_kwargs": {"output_frame": "icrs", **HASLAM_STATED},
            "bright_catalog_kwargs": {
                "allow_full_catalog": False,
                "max_rows": 5,
                "vizier_host": VIZIER_HOST,
                **stated("gleam_egc"),
            },
            "bright_catalog_flux_min_jy": TILING_FLOOR_JY,
            "bright_catalog_spectral_index_range": TILING_INDEX_RANGE,
        }
    )
    _name, kwargs = spec.to_loader_request(frequencies=[150e6])
    assert kwargs["bright_catalog_kwargs"] == {
        "allow_full_catalog": False,
        "max_rows": 5,
        "vizier_host": VIZIER_HOST,
        **stated("gleam_egc"),
    }


def test_a_vizier_bright_catalog_without_a_host_is_refused_before_any_request(
    precision: PrecisionConfig, fake_pygdsm: None, gleam_replay: _Replay
) -> None:
    """The default bright catalogue, GLEAM, is a VizieR one: with no
    ``vizier_host`` nothing is requested, neither map nor catalogue."""
    with pytest.raises(ValueError, match=r"bright_catalog_kwargs\['vizier_host'\]"):
        _ = realistic_foreground_sky(
            diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
            frequencies=np.array([150e6]),
            nside=16,
            precision=precision,
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
        )
    assert gleam_replay.requests == []


def test_the_stated_host_reaches_the_bright_catalog_load(
    precision: PrecisionConfig,
    fake_pygdsm: None,
    gleam_replay: _Replay,
    recipe_components: list[list[SkyModel]],
) -> None:
    _ = realistic_foreground_sky(
        diffuse_kwargs={**HASLAM_STATED, "output_frame": "icrs"},
        frequencies=np.array([150e6]),
        nside=16,
        precision=precision,
        bright_catalog_kwargs={
            "vizier_host": "vizier.idia.ac.za",
            **stated("gleam_egc"),
        },
        bright_catalog_flux_min_jy=TILING_FLOOR_JY,
        bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
    )
    (catalog,) = [sky for sky in recipe_components[0] if sky.point is not None]
    assert catalog.provenance.notes is not None
    assert catalog.provenance.notes.startswith(
        "vizier/gleam_egc (host=vizier.idia.ac.za"
    )


# ---------------------------------------------------------------------------
# Refusals that need no data come before any request (queue row 120)
# ---------------------------------------------------------------------------


def _haslam_declared(**changes: Any) -> Any:
    """The provenance the haslam loader declares, with ``changes``."""
    from radiosim.core.sky.loaders.diffuse import declared_diffuse_provenance

    provenance = declared_diffuse_provenance("haslam")
    assert provenance is not None
    return provenance.replace(**changes)


def _tiled(name: str, floor: float) -> dict[str, Any]:
    """``diffuse_kwargs`` declaring the haslam template subtracted at ``floor``
    at catalogue ``name``'s own frequency. Row 49: a floor must equal the
    scaled cut, so a test that needs a floor far above haslam's own 2 Jy at
    408 MHz (to stay above every Gaussian row) states a template cut there."""
    freq_mhz = {n: f for n, e, f in _CATALOG_FREQ_MHZ if not e}[name]
    return {
        "provenance": _haslam_declared(
            source_subtraction_threshold_jy=floor,
            source_subtraction_freq_hz=freq_mhz * 1e6,
        )
    }


@pytest.fixture
def diffuse_made(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The pygdsm probes and model constructions of a recipe call (the map is
    the constant 10 K)."""
    diffuse_mod = importlib.import_module("radiosim.core.sky.loaders.diffuse")
    made: list[str] = []

    class _FakePyGDSM:
        def __init__(self, **_kwargs: object) -> None:
            made.append("pygdsm")

        def generate(self, _freq: float) -> np.ndarray:
            return np.full(12 * 32**2, 10.0, dtype=np.float64)

    def probe(service: str, *_args: object, **_kwargs: object) -> None:
        made.append(f"probe {service}")

    def model_class(_path: str) -> type:
        return _FakePyGDSM

    monkeypatch.setattr(diffuse_mod, "require_service", probe)
    monkeypatch.setattr(diffuse_mod, "_resolve_model_class", model_class)
    return made


class TestRefusalsBeforeAnyRequest:
    @pytest.mark.parametrize("floor", [math.nan, math.inf, -math.inf])
    def test_a_non_finite_floor_requests_nothing(
        self, requests_made: _Requests, floor: float
    ) -> None:
        """With a fully subtracted template no threshold applies, so on the
        parent every value reached the loader: the map was requested, then
        the VizieR loader refused the floor."""
        with pytest.raises(ValueError) as refused:
            _ = _recipe(
                bright_catalog_flux_min_jy=floor,
                diffuse_kwargs={"provenance": _smooth_template_provenance()},
            )
        assert requests_made.diffuse == [] and requests_made.catalog == []
        assert re.search(
            r"^bright_catalog_flux_min_jy must be a finite number of Jy, got "
            + re.escape(repr(floor)),
            str(refused.value),
        )

    @pytest.mark.parametrize("floor", [math.nan, math.inf, -math.inf, "3.3"])
    def test_a_non_finite_sent_floor_requests_nothing(
        self, requests_made: _Requests, floor: object
    ) -> None:
        """Parent: the map was requested, then the loader refused the
        ``flux_limit`` it was sent."""
        with pytest.raises(ValueError) as refused:
            _ = _recipe(
                bright_catalog_kwargs={"flux_limit": floor},
                diffuse_kwargs={"provenance": _smooth_template_provenance()},
            )
        assert requests_made.diffuse == [] and requests_made.catalog == []
        assert re.search(
            r"^bright_catalog_kwargs\['flux_limit'\] must be a finite number",
            str(refused.value),
        )

    @pytest.mark.parametrize(
        ("name", "extra", "message"),
        [
            (
                "gleam",
                {"catalog": "gleam_egc_dr9"},
                "Unknown GLEAM catalog 'gleam_egc_dr9'. Available: "
                "['gleam_egc', 'gleam_gal', 'gleam_x_dr1', 'gleam_x_dr2']",
            ),
            (
                "lotss",
                {"release": "dr9"},
                "Unknown LoTSS release 'dr9'. Available: 'dr1', 'dr2'.",
            ),
            (
                "mals",
                {"release": "DR3"},
                "Unknown MALS release 'DR3'. Available: 'dr1', 'dr2'.",
            ),
            (
                "racs",
                {"band": "Ultra"},
                "Unknown RACS band 'ultra'. Available: ['high', 'low', 'mid']",
            ),
        ],
        ids=["gleam-catalog", "lotss-release", "mals-release", "racs-band"],
    )
    def test_an_unknown_table_requests_nothing(
        self,
        requests_made: _Requests,
        name: str,
        extra: dict[str, Any],
        message: str,
    ) -> None:
        """The loader's own refusal, word for word. Parent: the map was
        requested first, as the recipe read an unknown table as a catalogue
        of unknown frequency."""
        with pytest.raises(ValueError) as refused:
            _ = _recipe(bright_catalogs=name, bright_catalog_kwargs=extra)
        assert requests_made.diffuse == [] and requests_made.catalog == []
        assert re.search("^" + re.escape(message) + "$", str(refused.value))

    @pytest.mark.parametrize(
        ("name", "extra", "message"),
        [
            ("gleam", {"catalog": "x"}, "Unknown GLEAM catalog 'x'."),
            ("lotss", {"release": "x"}, "Unknown LoTSS release 'x'."),
            ("mals", {"release": "x"}, "Unknown MALS release 'x'."),
            ("racs", {"band": "X"}, "Unknown RACS band 'x'."),
        ],
        ids=["gleam", "lotss", "mals", "racs"],
    )
    def test_the_loader_refuses_the_same_name(
        self,
        requests_made: _Requests,
        name: str,
        extra: dict[str, Any],
        message: str,
    ) -> None:
        """A direct loader call still refuses the name, before any request."""
        from radiosim.core.sky.registry import loader_registry

        load = loader_registry.resolve_callable(name)
        with pytest.raises(ValueError, match=re.escape(message)):
            _ = load(
                flux_limit=TILING_FLOOR_JY,
                precision=PrecisionConfig.double(),
                **_with_vizier_host(name, extra),
            )
        assert requests_made.catalog == []

    @pytest.mark.parametrize(
        ("convention", "policy", "message"),
        [
            (
                MonopoleConvention.MEAN_SUBTRACTED,
                policy,
                "Cannot combine sky models with incompatible monopole conventions: "
                "'mean_subtracted' and 'absolute_no_cmb'.",
            )
            for policy in ("error", "warn", "allow")
        ]
        + [
            (
                MonopoleConvention.UNKNOWN,
                "error",
                "Sky model(s) 'haslam' have monopole_convention=UNKNOWN.",
            )
        ],
        ids=["mean-error", "mean-warn", "mean-allow", "unknown-error"],
    )
    @pytest.mark.parametrize("name", ["gleam", "nvss"])
    def test_a_declared_monopole_the_combination_refuses_requests_nothing(
        self,
        requests_made: _Requests,
        name: str,
        convention: MonopoleConvention,
        policy: str,
        message: str,
    ) -> None:
        """The combination's monopole rule refuses these whatever the
        catalogue holds (it checks an empty layer too). Parent: the map and
        the catalogue were requested, then the combination refused."""
        with pytest.raises(ValueError) as refused:
            _ = _recipe(
                bright_catalogs=name,
                bright_catalog_kwargs={"region": _CONE},
                diffuse_kwargs={
                    "provenance": _haslam_declared(monopole_convention=convention)
                },
                mixed_model_policy=policy,
            )
        assert requests_made.diffuse == [] and requests_made.catalog == []
        assert re.search("^" + re.escape(message), str(refused.value))

    def test_a_local_catalog_beside_a_mean_subtracted_map_requests_nothing(
        self, requests_made: _Requests
    ) -> None:
        """Parent: under ``allow`` the local catalogue was not checked before
        the map was requested."""
        with pytest.raises(ValueError) as refused:
            _ = _recipe(
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(flux_min=3.5),
                diffuse_kwargs={
                    "provenance": _haslam_declared(
                        monopole_convention=MonopoleConvention.MEAN_SUBTRACTED
                    )
                },
                mixed_model_policy="allow",
            )
        assert requests_made.diffuse == []
        assert re.search("incompatible monopole conventions", str(refused.value))

    @pytest.mark.parametrize("policy", ["warn", "allow"])
    def test_an_unknown_monopole_is_left_to_the_combination_under_its_policy(
        self, requests_made: _Requests, policy: str
    ) -> None:
        """Only ``error`` refuses an UNKNOWN convention; the recipe builds
        under the other two (the spy answers the catalogue with no row)."""
        with pytest.warns(UserWarning) if policy == "warn" else _no_raise():
            sky = _recipe(
                bright_catalog_kwargs={"region": _CONE},
                diffuse_kwargs={
                    "provenance": _haslam_declared(
                        monopole_convention=MonopoleConvention.UNKNOWN
                    )
                },
                mixed_model_policy=policy,
            )
        assert sky.healpix is not None
        assert requests_made.diffuse == ["probe pygdsm_data", "pygdsm"]
        assert requests_made.catalog == ["gleam_egc"]

    @pytest.mark.parametrize("policy", ["error", "allow"])
    def test_a_sent_floor_below_the_cut_loads_more_and_is_cut(
        self,
        diffuse_made: list[str],
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
        policy: str,
    ) -> None:
        """3.0 Jy is below haslam's 2 Jy at 408 MHz scaled to 200 MHz with
        -0.7 (3.294 Jy). Parent: refused under ``error``; under ``allow`` the
        sources haslam still holds were added a second time."""
        assert 3.0 < TILING_FLOOR_JY
        assert math.isclose(_haslam_cut_jy(200.0), TILING_FLOOR_JY, rel_tol=1e-12)
        _ = _recipe(
            bright_catalog_kwargs={"flux_limit": 3.0}, mixed_model_policy=policy
        )
        assert len(diffuse_made) == 2 and len(gleam_replay.requests) == 1
        _assert_rows(_bright_rows(recipe_components), _superset_rows_at(3.0))

    def test_a_sent_floor_above_the_cut_requests_nothing_and_at_it_builds(
        self, diffuse_made: list[str], gleam_replay: _Replay
    ) -> None:
        """Row 49: 3.5 Jy leaves sources from 3.294 to 3.5 Jy in neither layer
        (it used to build); the scaled cut itself builds."""
        with pytest.raises(
            ValueError,
            match=r"^Threshold-chain violation: bright_catalog_kwargs\['flux_limit'\]"
            r"=3\.5 Jy .*missing from the catalog",
        ):
            _ = _recipe(bright_catalog_kwargs={"flux_limit": 3.5, "region": _CONE})
        assert diffuse_made == [] and gleam_replay.requests == []
        sky = _recipe(
            bright_catalog_kwargs={"flux_limit": TILING_FLOOR_JY, "region": _CONE}
        )
        assert sky.healpix is not None
        assert diffuse_made == ["probe pygdsm_data", "pygdsm"]
        assert len(gleam_replay.requests) == 1


class TestSentFloorAgainstTheConfusionBand:
    """A floor sent in ``bright_catalog_kwargs`` held to the confusion band
    (0.5, 3.5) Jy beside a fully subtracted template, recipe floor 3.5 Jy, in
    a 10 deg cone. The combination never compares the catalogue with the
    confusion layer. On 6e69af9 every case built with no warning. On 8766bb2
    a network catalogue was refused under ``error`` only, a local one never,
    and ``warn`` was silent."""

    BAND = (0.5, 3.5)

    @pytest.fixture
    def loads(
        self, requests_made: _Requests, monkeypatch: pytest.MonkeyPatch
    ) -> Callable[[], list[str]]:
        """Every diffuse request, catalogue fetch and catalogue load made."""
        module = _recipe_module()
        original = module._load_bright_catalog
        local: list[str] = []

        def spy(name: str, *args: Any, **kwargs: Any) -> Any:
            local.append(f"load {name}")
            return original(name, *args, **kwargs)

        monkeypatch.setattr(module, "_load_bright_catalog", spy)
        return lambda: [*requests_made.diffuse, *requests_made.catalog, *local]

    def _call(self, catalog: str, sent: float, policy: str) -> SkyModel:
        if catalog == "tgss":
            kwargs: dict[str, Any] = {"flux_limit": sent}
        else:
            kwargs = _catalog_kwargs(
                flux_min=sent, reference_frequency_hz=150e6, dec_range_deg=5.0
            )
        return _recipe(
            bright_catalogs=catalog,
            bright_catalog_flux_min_jy=3.5,
            bright_catalog_kwargs=kwargs,
            diffuse_kwargs={"provenance": _smooth_template_provenance()},
            confusion_flux_range_jy=self.BAND,
            confusion_dn_ds="intema2017_tgss_150mhz",
            region=_CONE,
            mixed_model_policy=policy,
        )

    @staticmethod
    def _floor_name(catalog: str) -> str:
        return "flux_limit" if catalog == "tgss" else "flux_min"

    CASES = [
        pytest.param(
            5.0, "a source between 3.5 and 5 Jy would be in neither layer", id="gap"
        ),
        pytest.param(
            3.0, "a source between 3 and 3.5 Jy would be in both layers", id="overlap"
        ),
    ]

    @pytest.mark.parametrize("catalog", ["tgss", "test_sources"])
    @pytest.mark.parametrize(("sent", "says"), CASES)
    def test_error_refuses_before_any_load(
        self, loads: Callable[[], list[str]], catalog: str, sent: float, says: str
    ) -> None:
        with pytest.raises(ValueError) as refused:
            _ = self._call(catalog, sent, "error")
        assert loads() == []
        message = str(refused.value)
        assert message.startswith("Threshold-chain violation: confusion band")
        assert says in message
        assert f"bright_catalog_kwargs['{self._floor_name(catalog)}']" in message

    @pytest.mark.parametrize("catalog", ["tgss", "test_sources"])
    @pytest.mark.parametrize(("sent", "says"), CASES)
    def test_warn_builds_with_one_warning_naming_it(
        self, loads: Callable[[], list[str]], catalog: str, sent: float, says: str
    ) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sky = self._call(catalog, sent, "warn")
        band = [w for w in caught if "confusion band" in str(w.message)]
        assert len(band) == 1
        assert band[0].category is UserWarning
        assert says in str(band[0].message)
        assert f"bright_catalog_kwargs['{self._floor_name(catalog)}']" in str(
            band[0].message
        )
        assert sky.healpix is not None
        assert "pygdsm" in loads()

    @pytest.mark.parametrize("catalog", ["tgss", "test_sources"])
    @pytest.mark.parametrize(("sent", "says"), CASES)
    def test_allow_builds_silently(
        self, loads: Callable[[], list[str]], catalog: str, sent: float, says: str
    ) -> None:
        del says
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sky = self._call(catalog, sent, "allow")
        assert [w for w in caught if "confusion band" in str(w.message)] == []
        assert sky.healpix is not None
        assert "pygdsm" in loads()

    @pytest.mark.parametrize("policy", ["error", "warn", "allow"])
    def test_a_sent_floor_meeting_the_band_builds_silently(
        self, loads: Callable[[], list[str]], policy: str
    ) -> None:
        """1e-13 Jy above the band's top is within the chain's 1e-12 Jy
        tolerance, though it differs from the recipe floor."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sky = self._call("tgss", 3.5 + 1e-13, policy)
        assert [w for w in caught if "confusion band" in str(w.message)] == []
        assert sky.healpix is not None
        assert "tgss" in loads()

    def test_the_recipe_floor_itself_raises_under_every_policy(
        self, loads: Callable[[], list[str]]
    ) -> None:
        """Unchanged: only a sent floor follows the policy."""
        with pytest.raises(ValueError, match="in neither layer"):
            _ = _recipe(
                bright_catalogs="tgss",
                bright_catalog_flux_min_jy=5.0,
                diffuse_kwargs={"provenance": _smooth_template_provenance()},
                confusion_flux_range_jy=self.BAND,
                confusion_dn_ds="intema2017_tgss_150mhz",
                region=_CONE,
                mixed_model_policy="allow",
            )
        assert loads() == []


class _no_raise:
    """A context manager that expects nothing."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> None:
        return None


class TestLayerCoverageIsItsOwnRegion:
    """A region in ``bright_catalog_kwargs`` or ``diffuse_kwargs`` replaces
    the recipe's for that layer; its coverage is cut to the region it was
    loaded in. Pixel sets are computed here by the dot product, at the
    footprint's NSIDE."""

    A = (60.0, -30.0, 10.0)
    B = (180.0, -30.0, 10.0)

    @staticmethod
    def _cone(nside: int, ra: float, dec: float, radius: float) -> np.ndarray:
        """RING pixels whose centre is within the cone, by the dot product."""
        pix2vec = cast(Callable[..., Any], hp.pix2vec)
        centres = np.array(pix2vec(nside, np.arange(12 * nside**2)))
        ra_r, dec_r = math.radians(ra), math.radians(dec)
        axis = np.array(
            [
                math.cos(dec_r) * math.cos(ra_r),
                math.cos(dec_r) * math.sin(ra_r),
                math.sin(dec_r),
            ]
        )
        return np.flatnonzero(axis @ centres >= math.cos(math.radians(radius)))

    def _build(
        self,
        precision: PrecisionConfig,
        **options: Any,
    ) -> SkyModel:
        options.setdefault("diffuse_kwargs", {"output_frame": "icrs", **HASLAM_STATED})
        return realistic_foreground_sky(
            diffuse="haslam",
            bright_catalogs="test_sources",
            bright_catalog_flux_min_jy=TILING_FLOOR_JY,
            bright_catalog_spectral_index_range=TILING_INDEX_RANGE,
            frequencies=np.array([150e6]),
            nside=32,
            region=SkyRegion.sky_circle(*self.A),
            precision=precision,
            **options,
        )

    def test_a_catalog_region_is_the_catalog_layers_coverage(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        recipe_components: list[list[SkyModel]],
    ) -> None:
        """Parent: the bright layer claimed A cut to B, no pixel at all,
        though every source of it lies in B; the result claimed A alone."""
        sky = self._build(
            precision,
            bright_catalog_kwargs={
                **_catalog_kwargs(num_sources=400, flux_min=TILING_FLOOR_JY),
                "region": SkyRegion.sky_circle(*self.B),
            },
        )
        ((_diffuse, bright),) = recipe_components
        footprint = bright.provenance.coverage_footprint
        assert footprint is not None
        nside = footprint.nside
        np.testing.assert_array_equal(footprint.hpx_inds, self._cone(nside, *self.B))
        point = bright.point
        assert point is not None and point.ra_rad.size > 0
        ang2pix = cast(Callable[..., Any], hp.ang2pix)
        source_pixels: np.ndarray = ang2pix(
            nside,
            np.pi / 2 - np.asarray(point.dec_rad),
            np.asarray(point.ra_rad),
        )
        assert np.isin(source_pixels, footprint.hpx_inds).all()

        combined = sky.provenance.coverage_footprint
        assert sky.provenance.sky_coverage is SkyCoverage.PARTIAL_SKY
        assert combined is not None and combined.nside == nside
        np.testing.assert_array_equal(
            combined.hpx_inds,
            np.union1d(self._cone(nside, *self.A), self._cone(nside, *self.B)),
        )

    def test_a_diffuse_region_is_the_diffuse_layers_coverage(
        self,
        precision: PrecisionConfig,
        fake_pygdsm: None,
        recipe_components: list[list[SkyModel]],
    ) -> None:
        """Parent: the map loaded in B claimed A cut to B (no pixel)."""
        _ = self._build(
            precision,
            bright_catalog_kwargs=_catalog_kwargs(flux_min=TILING_FLOOR_JY),
            diffuse_kwargs={
                "output_frame": "icrs",
                **HASLAM_STATED,
                "region": SkyRegion.sky_circle(*self.B),
            },
        )
        ((diffuse, _bright),) = recipe_components
        footprint = diffuse.provenance.coverage_footprint
        assert footprint is not None
        np.testing.assert_array_equal(
            footprint.hpx_inds, self._cone(footprint.nside, *self.B)
        )


_WHOLE_SKY_REGIONS = [
    SkyRegion.coordinate_range(0.0, 360.0, -90.0, 90.0),
    SkyRegion.sky_circle(0.0, 0.0, 180.0),
]


class TestWholeSkyRegion:
    @pytest.mark.parametrize(
        "region", _WHOLE_SKY_REGIONS, ids=["coordinate-range", "circle-180"]
    )
    def test_a_region_covering_the_whole_sky_builds_full_sky(
        self, precision: PrecisionConfig, fake_pygdsm: None, region: SkyRegion
    ) -> None:
        """Parent: ``SkyProvenance`` refused PARTIAL_SKY with a footprint of
        every pixel (raised in ``filter_region`` of the bright layer)."""
        options: dict[str, Any] = {
            "diffuse": "haslam",
            "diffuse_kwargs": {**HASLAM_STATED, "output_frame": "icrs"},
            "bright_catalogs": "test_sources",
            "bright_catalog_kwargs": _catalog_kwargs(flux_min=TILING_FLOOR_JY),
            "bright_catalog_flux_min_jy": TILING_FLOOR_JY,
            "bright_catalog_spectral_index_range": TILING_INDEX_RANGE,
            "frequencies": np.array([150e6]),
            "nside": 16,
            "precision": precision,
        }
        sky = realistic_foreground_sky(region=region, **options)
        assert sky.provenance.sky_coverage is SkyCoverage.FULL_SKY
        assert sky.provenance.coverage_fraction == 1.0
        assert sky.provenance.coverage_footprint is None
        # Every pixel holds the 10 K map plus the sources, as without a region.
        whole = realistic_foreground_sky(**options)
        assert sky.healpix is not None
        np.testing.assert_array_equal(
            np.asarray(sky.healpix.to_dense().maps), _maps(whole)
        )


# ---------------------------------------------------------------------------
# The cut between the layers is the map's own (queue row 75)
# ---------------------------------------------------------------------------
#
# haslam lacks a source that reaches 2 Jy at 408 MHz. The recipe used to start
# the catalogue at that cut scaled to the catalogue's frequency with one index,
# -0.7, for every source: of the recorded GLEAM rows, 225 above the scaled cut
# are below 2 Jy at 408 MHz (in both layers), and 59 from 3.0 Jy up to it are
# above 2 Jy there (in neither).


def _cut(sky: SkyModel, index_range: tuple[float, float], **changes: Any) -> SkyModel:
    cut: Callable[..., SkyModel] = _recipe_module()._cut_at_diffuse_threshold
    return cut(
        sky,
        _haslam_declared(**changes),
        catalog_name="made",
        catalog_freq_hz=200e6,
        spectral_index_range=index_range,
        report=False,
    )


def _made_catalog(**columns: Any) -> SkyModel:
    """Sources at 200 MHz, complete from 1 to 100 Jy there."""
    from radiosim.core.sky import SkyProvenance, create_from_arrays

    n = len(columns["flux"])
    sky = create_from_arrays(
        ra_rad=np.linspace(0.1, 0.1 * n, n),
        dec_rad=np.zeros(n),
        ref_freq=np.full(n, 200e6),
        model_name="made",
        precision=PrecisionConfig.double(),
        brightness_conversion="rayleigh-jeans",
        **{key: np.asarray(value) for key, value in columns.items()},
    )
    return sky.replace(
        provenance=SkyProvenance(
            flux_completeness_jy=(1.0, 100.0),
            flux_completeness_freq_hz=200e6,
            monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        )
    )


def _fluxes(sky: SkyModel) -> list[float]:
    assert sky.point is not None
    out: list[float] = np.asarray(sky.point.flux, dtype=np.float64).tolist()
    return out


class TestCutAtTheMapsOwnFrequency:
    def test_the_layers_partition_the_recorded_catalogue(
        self,
        fake_pygdsm: None,
        gleam_replay: _Replay,
        recipe_components: list[list[SkyModel]],
    ) -> None:
        """Every one of the 2,080 recorded rows is in the catalogue layer if it
        reaches 2 Jy at 408 MHz with its own index, and in the map if not."""
        with pytest.warns(UserWarning, match="Fainter sources with such spectra"):
            _ = _recipe(
                bright_catalog_flux_min_jy=3.0,
                bright_catalog_spectral_index_range=(-2.5, -0.57),
            )
        layer = _bright_rows(recipe_components)
        lacked = _lacked_by_haslam(gleam_answers.answer_rows(gleam_answers.SUPERSET))
        _assert_rows(layer, lacked)
        assert len(lacked) == 1583
        # The shared-index cut, for the record of what it got wrong.
        shared = {
            row
            for row in _expected_rows(gleam_answers.SUPERSET)
            if row[2] >= _haslam_cut_jy(200.0)
        }
        assert len(shared - set(lacked)) == 225
        assert len(set(lacked) - shared) == 59

        ((_diffuse, bright),) = recipe_components
        provenance = bright.provenance
        assert provenance.flux_completeness_jy == (2.0, math.inf)
        assert provenance.flux_completeness_freq_hz == 408e6
        assert provenance.notes is not None
        assert (
            "cut at >= 2 Jy at 408 MHz with each source's own spectrum to match the "
            "diffuse map (1583 of 2080 sources kept)" in provenance.notes
        )

    def test_the_warning_counts_the_spectra_the_floor_does_not_allow_for(
        self, fake_pygdsm: None, gleam_replay: _Replay
    ) -> None:
        """A 3.0 Jy floor holds a source of 2 Jy at 408 MHz up to the index
        ln(2/3) / ln(408/200) = -0.569; the kept rows beyond it are counted
        from the text."""
        kept = [
            row
            for row in gleam_answers.answer_rows(gleam_answers.SUPERSET)
            if _lacked_by_haslam([row])
        ]
        limit = math.log(2.0 / 3.0) / math.log(408.0 / 200.0)
        cells = [gleam_answers.row_cells(row)[3].strip() for row in kept]
        beyond = sum(1 for cell in cells if cell and float(cell) > limit)
        with pytest.warns(UserWarning) as caught:
            _ = _recipe(
                bright_catalog_flux_min_jy=3.0,
                bright_catalog_spectral_index_range=(-2.5, -0.57),
            )
        (message,) = [
            str(w.message)
            for w in caught
            if "Fainter sources with such spectra" in str(w.message)
        ]
        assert f"{beyond} of the 1583 'gleam' sources kept" in message

    def test_a_floor_that_holds_every_loaded_spectrum_does_not_warn(
        self, requests_made: _Requests
    ) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # test_sources are flat: 2 Jy at 408 MHz is 2 Jy at 200 MHz.
            _ = _recipe(
                bright_catalogs="test_sources",
                bright_catalog_kwargs=_catalog_kwargs(),
                bright_catalog_flux_min_jy=2.0,
                bright_catalog_spectral_index_range=(-1.0, 0.0),
            )
        assert [w for w in caught if "Fainter sources" in str(w.message)] == []

    def test_each_source_is_cut_with_its_own_spectrum(self) -> None:
        """Fluxes at 200 MHz around the shared cut of 3.294 Jy; by hand, at
        408 MHz: 10 * 2.04**-2.5 = 1.68, 1.1 * 2.04**0.9 = 2.09,
        3.2 * 2.04**-0.6 = 2.09, 3.4 * 2.04**-0.8 = 1.92."""
        sky = _made_catalog(
            flux=[10.0, 1.1, 3.2, 3.4], spectral_index=[-2.5, 0.9, -0.6, -0.8]
        )
        cut = _cut(sky, (-2.5, 0.9))
        assert _fluxes(cut) == [1.1, 3.2]
        assert cut.provenance.flux_completeness_freq_hz == 408e6

    def test_a_curved_spectrum_is_cut_where_it_goes(self) -> None:
        """Two sources of one flux and one index, log10 curvature c: at 408 MHz
        3 * 10**(-0.4 x + c x**2) with x = log10(2.04) = 0.30963 is 2.256 Jy
        for c = 0 and 1.809 Jy for c = -1."""
        sky = _made_catalog(
            flux=[3.0, 3.0],
            spectral_index=[-0.4, -0.4],
            spectral_coeffs=[[-0.4, 0.0], [-0.4, -1.0]],
        )
        cut = _cut(sky, (-2.5, 0.9))
        assert cut.point is not None and sky.point is not None
        np.testing.assert_array_equal(cut.point.ra_rad, sky.point.ra_rad[:1])

    @pytest.mark.parametrize(
        ("index_range", "band"),
        [
            # Every source of 2 Jy at 408 MHz was loaded; one of 100 Jy at
            # 200 MHz with the lowest index has 100 * 2.04**-2.5 there.
            ((-2.5, 0.9), (2.0, 100.0 * 2.04**-2.5)),
            # With an index of 2 a source on the 1 Jy floor has 2.04**2 Jy at
            # 408 MHz: complete only from there.
            ((0.0, 2.0), (2.04**2, 100.0)),
        ],
    )
    def test_the_band_is_stated_at_the_maps_frequency(
        self, index_range: tuple[float, float], band: tuple[float, float]
    ) -> None:
        sky = _made_catalog(flux=[10.0], spectral_index=[0.0])
        got = _cut(sky, index_range).provenance.flux_completeness_jy
        assert got == pytest.approx(band, rel=1e-13)

    def test_a_per_channel_map_is_left_to_the_combination(self) -> None:
        from radiosim.core.sky import SubtractionGateMode

        sky = _made_catalog(flux=[10.0, 1.1], spectral_index=[-2.5, 0.9])
        cut = _cut(
            sky,
            (-2.5, 0.9),
            source_subtraction_gate_mode=SubtractionGateMode.PER_CHANNEL,
        )
        assert cut is sky

    def test_a_sampled_spectrum_without_the_maps_frequency_is_refused(self) -> None:
        """Nothing states its flux at 408 MHz, and no index stands in."""
        from radiosim.core.sky.containers import PointSourceData, PointSpectrum

        sky = _made_catalog(flux=[10.0], spectral_index=[0.0])
        zero = np.zeros(1)
        sampled = sky.replace(
            point=PointSourceData(
                ra_rad=zero,
                dec_rad=zero,
                flux=np.array([10.0]),
                spectral_index=zero,
                stokes_q=zero,
                stokes_u=zero,
                stokes_v=zero,
                ref_freq=np.array([200e6]),
                spectrum=PointSpectrum(
                    flux=np.array([[10.0]]), frequencies=np.array([200e6])
                ),
            )
        )
        with pytest.raises(ValueError, match="realistic_foreground_sky cut of bright"):
            _ = _cut(sampled, (-2.5, 0.9))

    @pytest.mark.parametrize(
        ("name", "freq_mhz", "deciding"),
        [("gleam", 200.0, 0.5), ("nvss", 1400.0, -2.0)],
    )
    def test_the_index_farthest_from_the_map_sets_the_floor(
        self,
        requests_made: _Requests,
        name: str,
        freq_mhz: float,
        deciding: float,
    ) -> None:
        """Below 408 MHz the most inverted source is the faintest, above it the
        steepest."""
        highest = 2.0 * (freq_mhz / 408.0) ** deciding
        options: dict[str, Any] = {
            "bright_catalogs": name,
            "bright_catalog_spectral_index_range": (-2.0, 0.5),
            "region": _CONE,
        }
        with pytest.raises(ValueError, match="Threshold-chain violation") as refused:
            _ = _recipe(bright_catalog_flux_min_jy=highest * (1 + 1e-9), **options)
        stated_floor = re.search(r"as faint as (\S+) Jy", str(refused.value))
        assert stated_floor is not None
        assert float(stated_floor[1]) == pytest.approx(highest, rel=1e-13)
        assert requests_made.diffuse == [] and requests_made.catalog == []
        _ = _recipe(bright_catalog_flux_min_jy=highest * (1 - 1e-9), **options)
        assert requests_made.catalog != []


class TestSpectralIndexRangeIsStated:
    def test_it_is_required_beside_haslam_before_any_request(
        self, requests_made: _Requests
    ) -> None:
        with pytest.raises(ValueError, match="range is required beside a diffuse map"):
            _ = _recipe(bright_catalog_spectral_index_range=None)
        assert requests_made.diffuse == [] and requests_made.catalog == []

    def test_it_is_refused_beside_a_fully_subtracted_map(
        self, requests_made: _Requests
    ) -> None:
        with pytest.raises(ValueError, match="has no use beside"):
            _ = _recipe(
                diffuse_kwargs={"provenance": _smooth_template_provenance()},
                bright_catalog_spectral_index_range=(-2.5, 0.5),
            )
        assert requests_made.diffuse == [] and requests_made.catalog == []

    @pytest.mark.parametrize(
        "value", [(0.5, -2.5), (-2.5,), (-2.5, math.nan), -0.7, "ab", (True, 2.0)]
    )
    def test_a_malformed_range_requests_nothing(
        self, requests_made: _Requests, value: Any
    ) -> None:
        with pytest.raises(ValueError, match="must be two finite numbers"):
            _ = _recipe(bright_catalog_spectral_index_range=value)
        assert requests_made.diffuse == [] and requests_made.catalog == []

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (None, "range is required beside a diffuse map"),
            ([0.5, -2.5], "must be two finite numbers"),
        ],
    )
    def test_a_document_is_refused_at_validation(
        self, value: list[float] | None, message: str
    ) -> None:
        from radiosim.io.config import parse_sky_source_config

        document: dict[str, Any] = {
            "kind": "realistic_foreground",
            "diffuse_kwargs": {"output_frame": "icrs", **HASLAM_STATED},
            "bright_catalog_kwargs": {
                "vizier_host": VIZIER_HOST,
                **stated("gleam_egc"),
            },
            "bright_catalog_flux_min_jy": 0.9,
        }
        if value is not None:
            document["bright_catalog_spectral_index_range"] = value
        with pytest.raises(ValueError, match=message):
            _ = parse_sky_source_config(document)
        document["bright_catalog_spectral_index_range"] = [-2.5, 1.1]
        _name, kwargs = parse_sky_source_config(document).to_loader_request(
            frequencies=[150e6]
        )
        assert kwargs["bright_catalog_spectral_index_range"] == (-2.5, 1.1)
