"""Diffuse loader conventions: PySM3 CMB presets, GSM2016 precision and units,
the Haslam index and range, and how the CMB enters a pygdsm map.

Oracles are independent of the loader: the PySM3 preset classes as written in
PySM3 3.4's ``presets.cfg``, closed forms with CODATA 2018 constants from
``scipy.constants``, and pygdsm called directly.
"""

from __future__ import annotations

import sys
import types

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky import MonopoleConvention
from radiosim.core.sky.loaders.diffuse import load_pysm3

# ---------------------------------------------------------------------------
# PySM3 CMB presets (medium 49)
# ---------------------------------------------------------------------------

#: Preset -> class, copied by hand from PySM3 3.4.0 ``data/presets.cfg``.
_PRESET_CLASSES = {
    "s1": "PowerLaw",
    "d1": "ModifiedBlackBody",
    "f1": "PowerLaw",
    "c1": "CMBLensed",
    "c2": "CMBMap",
    "c3": "WebSkyCMB",
    "c4": "WebSkyCMB",
    "co1": "COLines",
    "co2": "COLines",
    "co3": "COLines",
    "cib1": "WebSkyCIB",
}


def test_cmb_presets_are_the_cmb_classes_of_the_installed_pysm3():
    pytest.importorskip("pysm3")
    from radiosim.core.sky.loaders.diffuse import pysm3_cmb_presets

    assert pysm3_cmb_presets(["c1", "c2", "c3", "c4"]) == ["c1", "c2", "c3", "c4"]
    assert pysm3_cmb_presets(["co1", "co2", "co3", "cib1", "s1", "d1"]) == []


def _install_fake_pysm3(monkeypatch) -> None:
    units = types.ModuleType("pysm3.units")
    units.Hz = 1.0
    units.K_RJ = object()
    units.cmb_equivalencies = lambda _freq: []

    class Emission:
        def __init__(self, data):
            self._data = data
            self.shape = data.shape

        def to(self, *_args, **_kwargs):
            return self

        def __getitem__(self, index):
            return self._data[index]

    class Sky:
        def __init__(self, nside, preset_strings):
            self.nside = nside

        def get_emission(self, _freq):
            return Emission(np.full((1, hp.nside2npix(self.nside)), 5.0))

    sky_module = types.ModuleType("pysm3.sky")
    sky_module.PRESET_MODELS = {
        name: {"class": cls, "max_nside": 8} for name, cls in _PRESET_CLASSES.items()
    }
    pysm3 = types.ModuleType("pysm3")
    pysm3.Sky = Sky
    pysm3.units = units
    pysm3.sky = sky_module
    pysm3.__version__ = "3.4.0"
    monkeypatch.setitem(sys.modules, "pysm3", pysm3)
    monkeypatch.setitem(sys.modules, "pysm3.units", units)
    monkeypatch.setitem(sys.modules, "pysm3.sky", sky_module)


def _pysm3_provenance(components):
    sky = load_pysm3(
        components=components,
        nside=4,
        frequencies=np.array([150e6]),
        output_frame="galactic",
        precision=PrecisionConfig.double(),
    )
    return sky.provenance


@pytest.mark.parametrize("components", [["co1"], ["cib1"], ["co2", "s1"]])
def test_pysm3_non_cmb_c_presets_are_absolute_without_cmb(monkeypatch, components):
    _install_fake_pysm3(monkeypatch)
    provenance = _pysm3_provenance(components)
    assert provenance.monopole_convention is MonopoleConvention.ABSOLUTE_NO_CMB
    assert "CMB anisotropy" not in provenance.notes


@pytest.mark.parametrize("components", [["c1"], ["c3", "c4"]])
def test_pysm3_cmb_presets_alone_are_mean_subtracted(monkeypatch, components):
    _install_fake_pysm3(monkeypatch)
    provenance = _pysm3_provenance(components)
    assert provenance.monopole_convention is MonopoleConvention.MEAN_SUBTRACTED
    assert "no 2.725 K monopole" in provenance.notes


def test_pysm3_galaxy_plus_cmb_anisotropy_has_no_cmb_monopole(monkeypatch):
    _install_fake_pysm3(monkeypatch)
    provenance = _pysm3_provenance(["s1", "c1"])
    assert provenance.monopole_convention is MonopoleConvention.ABSOLUTE_NO_CMB
    assert "CMB anisotropy only (c1)" in provenance.notes
