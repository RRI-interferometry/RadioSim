"""Tests for diffuse HEALPix loader behavior."""

from __future__ import annotations

import sys
import types

import healpy as hp
import numpy as np

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import (
    MonopoleConvention,
    SkyCoverage,
    SkyProvenance,
    SkyRegion,
    SourceSubtractionStatus,
)
from radiosim.core.sky.loaders.diffuse import load_pysm3


def _install_fake_pysm3(monkeypatch, *, map_value: float = 42.0) -> None:
    fake_units = types.ModuleType("pysm3.units")
    fake_units.Hz = 1.0
    fake_units.K_RJ = object()
    fake_units.cmb_equivalencies = lambda _freq: []

    class FakeEmission:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape
            # A Quantity's numbers in its native unit.
            self.value = data

        def to(
            self, _unit: object, equivalencies: object | None = None
        ) -> FakeEmission:
            return self

        def __getitem__(self, index: int) -> np.ndarray:
            return self._data[index]

    class FakeSky:
        def __init__(self, nside: int, preset_strings: list[str]) -> None:
            self.nside = nside
            self.preset_strings = preset_strings

        def get_emission(self, _freq: float) -> FakeEmission:
            npix = hp.nside2npix(self.nside)
            data = np.full((1, npix), map_value, dtype=np.float64)
            return FakeEmission(data)

    # The presets table the loader reads the native NSIDE from.
    fake_sky_module = types.ModuleType("pysm3.sky")
    fake_sky_module.PRESET_MODELS = {"s1": {"max_nside": 16}}

    fake_pysm3 = types.ModuleType("pysm3")
    fake_pysm3.Sky = FakeSky
    fake_pysm3.units = fake_units
    fake_pysm3.sky = fake_sky_module

    monkeypatch.setitem(sys.modules, "pysm3", fake_pysm3)
    monkeypatch.setitem(sys.modules, "pysm3.units", fake_units)
    monkeypatch.setitem(sys.modules, "pysm3.sky", fake_sky_module)


def test_pysm3_region_returns_sparse_partial_sky(monkeypatch):
    _install_fake_pysm3(monkeypatch)
    precision = PrecisionConfig.double()

    sky = load_pysm3(
        output_frame="icrs",
        components="s1",
        nside=8,
        frequencies=np.array([150e6]),
        region=SkyRegion.sky_circle(180.0, -30.0, 10.0),
        precision=precision,
    )

    assert sky.healpix is not None
    assert sky.healpix.is_sparse
    assert sky.healpix.n_pixels < sky.healpix.full_n_pixels
    assert sky.provenance.sky_coverage is SkyCoverage.PARTIAL_SKY
    assert sky.provenance.monopole_k is None


def test_pysm3_full_sky_monopole_uses_full_map(monkeypatch):
    _install_fake_pysm3(monkeypatch, map_value=37.0)
    precision = PrecisionConfig.double()

    sky = load_pysm3(
        output_frame="icrs",
        components="s1",
        nside=4,
        frequencies=np.array([150e6]),
        precision=precision,
    )

    assert sky.healpix is not None
    assert not sky.healpix.is_sparse
    assert sky.provenance.sky_coverage is SkyCoverage.FULL_SKY
    assert sky.provenance.monopole_k == 37.0


def test_pysm3_accepts_provenance_override(monkeypatch):
    _install_fake_pysm3(monkeypatch, map_value=37.0)
    precision = PrecisionConfig.double()
    override = SkyProvenance(
        sky_coverage=SkyCoverage.FULL_SKY,
        monopole_convention=MonopoleConvention.ABSOLUTE_NO_CMB,
        source_subtraction=SourceSubtractionStatus.NONE,
        notes="manual-pysm3",
    )

    sky = load_pysm3(
        output_frame="icrs",
        components="s1",
        nside=4,
        frequencies=np.array([150e6]),
        precision=precision,
        provenance=override,
    )

    assert sky.healpix is not None
    assert not sky.healpix.is_sparse
    assert sky.provenance == override


def test_pysm3_defaults_to_rayleigh_jeans(monkeypatch):
    """PySM3 emission is converted to K_RJ, so the default must be RJ."""
    from radiosim.core.sky.containers.constants import BrightnessConversion

    _install_fake_pysm3(monkeypatch)

    sky = load_pysm3(
        output_frame="icrs",
        components="s1",
        nside=8,
        frequencies=np.array([150e6]),
        precision=PrecisionConfig.double(),
    )

    assert sky.brightness_conversion is BrightnessConversion.RAYLEIGH_JEANS
