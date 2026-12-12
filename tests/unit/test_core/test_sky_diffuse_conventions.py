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


@pytest.fixture(autouse=True)
def _probe_no_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cached template data is read without asking whether its host answers."""

    def unreachable(_host: str, _port: int, _timeout: float) -> bool:
        return False

    monkeypatch.setattr("radiosim.utils.network._check_socket", unreachable)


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


def _install_fake_pysm3(monkeypatch, emitted: float = 5.0) -> None:
    units = types.ModuleType("pysm3.units")
    units.Hz = 1.0
    units.K_RJ = object()
    units.cmb_equivalencies = lambda _freq: []

    class Emission:
        def __init__(self, data):
            self._data = data
            self.shape = data.shape

        @property
        def value(self):
            return self._data

        def to(self, *_args, **_kwargs):
            return self

        def __getitem__(self, index):
            return self._data[index]

    class Sky:
        def __init__(self, nside, preset_strings):
            self.nside = nside

        def get_emission(self, _freq):
            return Emission(np.full((1, hp.nside2npix(self.nside)), emitted))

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


# ---------------------------------------------------------------------------
# Q/U rotation and healpy's pixel-weight cache (cmp-code-9)
# ---------------------------------------------------------------------------


def _iqu(nside: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(73)
    npix = hp.nside2npix(nside)
    return tuple(rng.normal(size=npix) for _ in range(3))  # type: ignore[return-value]


def _galactic_to_icrs() -> np.ndarray:
    from radiosim.core.sky.operations.frame_conversion import frame_rotation_matrix

    return frame_rotation_matrix("galactic", "icrs")


def test_missing_pixel_weights_refuse_instead_of_dropping_the_weights(monkeypatch):
    """healpy would log a warning and rotate unweighted; that changes Q/U."""
    from astropy.utils import data

    from radiosim.core.sky import rotate_linear_polarization

    def unavailable(*_args, **_kwargs):
        raise OSError("not cached, no network")

    monkeypatch.setattr(data, "get_pkg_data_filename", unavailable)
    i_row, q_row, u_row = _iqu(32)
    with pytest.raises(RuntimeError, match="pixel-weight file for NSIDE 32"):
        rotate_linear_polarization(i_row, q_row, u_row, _galactic_to_icrs())


@pytest.mark.parametrize("offline", [True, False])
def test_weight_lookup_makes_no_network_attempt_under_the_offline_policy(
    monkeypatch, offline
):
    """A weight file that is not cached (NSIDE 8192, 400 MB, never fetched in
    tests): offline, the lookup reads the cache only and raises with no
    connection attempt; online it tries the network (blocked here)."""
    import socket

    from astropy.utils.data import is_url_in_cache

    from radiosim.core.sky.operations.frame_conversion import (
        PixelWeightsUnavailableError,
        require_pixel_weights,
    )
    from radiosim.utils.network import offline_policy, set_offline_policy

    nside = 8192
    name = f"full_weights/healpix_full_weights_nside_{nside:04d}.fits"
    if is_url_in_cache(f"https://healpy.github.io/healpy-data/{name}"):
        pytest.skip("the NSIDE 8192 weight file is cached")
    attempts: list[object] = []

    def refuse(_self, address, *_args):
        attempts.append(address)
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)

    def refuse_lookup(host, *_args, **_kwargs):
        attempts.append(host)
        raise OSError("DNS blocked in tests")

    monkeypatch.setattr(socket, "getaddrinfo", refuse_lookup)
    previous = offline_policy()
    set_offline_policy(offline)
    try:
        with pytest.raises(PixelWeightsUnavailableError) as raised:
            require_pixel_weights(nside)
    finally:
        set_offline_policy(previous)
    if offline:
        assert attempts == []
        assert "offline policy" in str(raised.value)
    else:
        assert attempts


def test_below_nside_32_the_rotation_never_looks_for_weights(monkeypatch):
    """healpy publishes no weight file below NSIDE 32: no lookup, no download."""
    from astropy.utils import data

    from radiosim.core.sky import rotate_linear_polarization

    calls: list[str] = []

    def record(name, *_args, **_kwargs):
        calls.append(name)
        raise OSError("not available")

    monkeypatch.setattr(data, "get_pkg_data_filename", record)
    i_row, q_row, u_row = _iqu(16)
    q_out, u_out = rotate_linear_polarization(i_row, q_row, u_row, _galactic_to_icrs())
    assert calls == []
    assert np.all(np.isfinite(q_out)) and np.all(np.isfinite(u_out))


# ---------------------------------------------------------------------------
# PySM3 evaluation precision, measured per load (cmp-code-10)
# ---------------------------------------------------------------------------


def test_pysm3_provenance_counts_the_float32_exact_values_it_emitted(monkeypatch):
    """The note reports a measurement on the load's own values, not a claim
    about the release: 5.0 is a float32 number, 0.1 is not."""
    npix = hp.nside2npix(8)  # the fake presets' working NSIDE (max_nside)
    _install_fake_pysm3(monkeypatch, emitted=5.0)
    monkeypatch.setattr(sys.modules["pysm3"], "__version__", "3.4.0")
    notes = _pysm3_provenance(["s1"]).notes
    assert f"pysm3 3.4.0: all {npix} emitted values are exact float32" in notes
    _install_fake_pysm3(monkeypatch, emitted=0.1)
    monkeypatch.setattr(sys.modules["pysm3"], "__version__", "3.4.6")
    notes = _pysm3_provenance(["c1"]).notes
    assert f"pysm3 3.4.6: 0 of {npix} emitted values are exact float32" in notes
    assert "float32-limited" not in notes


# ---------------------------------------------------------------------------
# pygdsm: GSM2016 precision and units, Haslam index and range, the CMB
# (T2:sky-diffuse-loaders-F13, F14, F18, F19)
#
# These read pygdsm's own data and are skipped unless it is already in the
# astropy download cache: they never download.
# ---------------------------------------------------------------------------

_T0 = 2.725  # pygdsm's CMB temperature


def _codata():
    from scipy import constants

    return constants.h, constants.k, constants.c


def _rj_cmb(nu: float) -> float:
    """Rayleigh-Jeans brightness of the 2.725 K CMB, closed form, CODATA 2018."""
    h, k, _ = _codata()
    x = h * nu / (k * _T0)
    return _T0 * x / np.expm1(x)


def _linearized_cmb(nu: float) -> float:
    """``T0 dB/dT`` of the 2.725 K CMB in K_RJ, closed form, CODATA 2018."""
    h, k, _ = _codata()
    x = h * nu / (k * _T0)
    return _T0 * x**2 * np.exp(x) / np.expm1(x) ** 2


def _k_rj_per_mjysr(nu: float) -> float:
    _, k, c = _codata()
    return 1e-20 * c**2 / (2.0 * k * nu**2)


def _require_cached(attribute: str) -> None:
    pygdsm_data = pytest.importorskip("pygdsm.component_data")
    from astropy.utils.data import is_url_in_cache

    urls = getattr(pygdsm_data, attribute)
    if not any(is_url_in_cache(url) for url in urls):
        pytest.skip(f"pygdsm data {attribute} is not cached (no download in tests)")


def _pygdsm(name: str, **kwargs):
    import pygdsm

    return getattr(pygdsm, name)(freq_unit="Hz", **kwargs)


def _load(model: str, frequency: float, nside: int, **kwargs) -> np.ndarray:
    from radiosim.core.sky.loaders.diffuse import load_diffuse_sky

    sky = load_diffuse_sky(
        model=model,
        nside=nside,
        frequencies=np.array([frequency]),
        output_frame="galactic",
        precision=PrecisionConfig.double(),
        **kwargs,
    )
    return np.asarray(sky.healpix.maps[0], dtype=np.float64)


def _gsm2016_mjysr_oracle(nu: float) -> np.ndarray:
    """GSM2016 intensity (MJy/sr, RING, default hi resolution and pchip) in
    float64, from pygdsm's PCA tables: scipy's pchip in log frequency, a
    matrix product over the six components, healpy's NEST->RING reorder."""
    import astropy.units as u
    from scipy.interpolate import pchip

    gsm = _pygdsm("GlobalSkyModel16", data_unit="MJysr", include_cmb=False)
    spec = np.asarray(gsm.spec_nf, dtype=np.float64)
    ln_nu = np.log((np.array(nu) * u.Hz).to(u.GHz).value)
    components = np.array(
        [pchip(np.log(spec[0]), spec[2 + i])(ln_nu) for i in range(6)]
    )
    scaling = np.exp(pchip(np.log(spec[0]), np.log(spec[1]))(ln_nu))
    nested = (np.asarray(gsm.map_ni, dtype=np.float64).T @ components) * scaling
    return hp.reorder(nested, n2r=True)


@pytest.mark.slow
def test_gsm2016_is_float64_and_converted_with_codata():
    """pygdsm rounds GSM2016 to float32 and converts to K_RJ with truncated
    k and c (-3.78e-6); the load keeps float64 and uses CODATA 2018."""
    _require_cached("GSM2016_DATA_URL")
    nu = 150e6
    loaded = _load("gsm2016", nu, 1024)
    oracle = _gsm2016_mjysr_oracle(nu) * _k_rj_per_mjysr(nu)
    # Equal to a float64 PCA sum far below float32 resolution: a sum rounded
    # to float32 (up to 6e-8 relative) fails this. The two sums differ only in
    # summation order: 7e-13 at most, in pixels where the components cancel.
    np.testing.assert_allclose(loaded, oracle, rtol=1e-11, atol=0.0)
    # pygdsm's own map is that sum in float32: it agrees with the load only to
    # float32 rounding (2**-24) and differs from it by more than 1e-9.
    reference_mjysr = np.asarray(
        _pygdsm("GlobalSkyModel16", data_unit="MJysr", include_cmb=False).generate(nu)
    )
    assert reference_mjysr.dtype == np.float32
    expected = reference_mjysr.astype(np.float64) * _k_rj_per_mjysr(nu)
    relative = np.abs(loaded / expected - 1.0)
    assert np.max(relative) <= 2.0**-24
    assert np.max(relative) > 1e-9


@pytest.mark.slow
def test_gsm2016_float64_sum_rounds_to_pygdsm_bit_for_bit():
    """Rounded to float32, the float64 sum is pygdsm's ``generate``. 150 MHz
    with cubic interpolation is the case where converting to GHz as
    ``150e6 / 1e9`` instead of through astropy units, as pygdsm does, moved
    2 of 12.6 million pixels by one float32 ulp."""
    _require_cached("GSM2016_DATA_URL")
    from radiosim.core.sky.loaders.diffuse import gsm2016_mjysr_float64

    nu = 150e6
    gsm = _pygdsm(
        "GlobalSkyModel16", data_unit="MJysr", include_cmb=False, interpolation="cubic"
    )
    np.testing.assert_array_equal(
        np.single(gsm2016_mjysr_float64(gsm, nu)), np.asarray(gsm.generate(nu))
    )


def test_haslam_takes_the_stated_index_and_refuses_none():
    _require_cached("HASLAM_DATA_URL")
    nu = 50e6
    oracle = np.asarray(
        _pygdsm("HaslamSkyModel", spectral_index=-2.5, include_cmb=False).generate(nu),
        dtype=np.float64,
    )
    loaded = _load(
        "haslam",
        nu,
        512,
        haslam_spectral_index=-2.5,
        cmb_brightness="thermodynamic",
    )
    np.testing.assert_array_equal(loaded, oracle)
    with pytest.raises(ValueError, match="haslam_spectral_index"):
        _load("haslam", nu, 512, cmb_brightness="thermodynamic")


def test_haslam_rayleigh_jeans_cmb_removal_is_carried_by_the_power_law():
    """pygdsm removed 2.725 K from the 408 MHz map; under ``rayleigh_jeans``
    the removed CMB is its RJ brightness at 408 MHz, scaled like the map."""
    _require_cached("HASLAM_DATA_URL")
    nu, beta = 150e6, -2.55
    pygdsm_map = np.asarray(
        _pygdsm("HaslamSkyModel", spectral_index=beta, include_cmb=False).generate(nu),
        dtype=np.float64,
    )
    correction = (_T0 - _rj_cmb(408e6)) * (nu / 408e6) ** beta
    loaded = _load(
        "haslam", nu, 512, haslam_spectral_index=beta, cmb_brightness="rayleigh_jeans"
    )
    np.testing.assert_allclose(loaded - pygdsm_map, correction, rtol=1e-9, atol=0)
    with_cmb = _load(
        "haslam",
        nu,
        512,
        haslam_spectral_index=beta,
        cmb_brightness="rayleigh_jeans",
        include_cmb=True,
    )
    np.testing.assert_allclose(with_cmb - loaded, _rj_cmb(nu), rtol=1e-9, atol=0)


@pytest.mark.parametrize("frequency", [1e6, 200e9])
def test_haslam_frequencies_outside_its_range_are_refused(frequency):
    from radiosim.core.sky.loaders.diffuse import load_diffuse_sky

    with pytest.raises(ValueError, match="haslam is defined from 10 to 100000 MHz"):
        load_diffuse_sky(
            model="haslam",
            nside=8,
            frequencies=np.array([frequency]),
            output_frame="galactic",
            precision=PrecisionConfig.double(),
            haslam_spectral_index=-2.6,
            cmb_brightness="thermodynamic",
        )


@pytest.mark.parametrize("frequency", [10e6, 150e6, 94e9])
def test_gsm2008_cmb_in_each_form(frequency):
    _require_cached("GSM_DATA_URL")
    without = np.asarray(
        _pygdsm("GlobalSkyModel", include_cmb=False).generate(frequency),
        dtype=np.float64,
    )
    pygdsm_with = np.asarray(
        _pygdsm("GlobalSkyModel", include_cmb=True).generate(frequency),
        dtype=np.float64,
    )
    thermodynamic = _load(
        "gsm2008", frequency, 512, include_cmb=True, cmb_brightness="thermodynamic"
    )
    np.testing.assert_array_equal(thermodynamic, pygdsm_with)
    rayleigh_jeans = _load(
        "gsm2008", frequency, 512, include_cmb=True, cmb_brightness="rayleigh_jeans"
    )
    np.testing.assert_allclose(
        rayleigh_jeans - without, _rj_cmb(frequency), rtol=1e-9, atol=0
    )
    linearized = _load(
        "gsm2008", frequency, 512, include_cmb=True, cmb_brightness="linearized"
    )
    np.testing.assert_allclose(
        linearized - without, _linearized_cmb(frequency), rtol=1e-9, atol=0
    )


@pytest.mark.parametrize("frequency", [10e6, 408e6])
def test_lfsm_cmb_in_each_form(frequency):
    """pygdsm subtracts 2.725 K from each LFSM map unless include_cmb."""
    _require_cached("LFSM_DATA_URL")
    pygdsm_without = np.asarray(
        _pygdsm("LowFrequencySkyModel", include_cmb=False).generate(frequency),
        dtype=np.float64,
    )
    pygdsm_with = np.asarray(
        _pygdsm("LowFrequencySkyModel", include_cmb=True).generate(frequency),
        dtype=np.float64,
    )
    thermodynamic = _load(
        "lfsm", frequency, 256, include_cmb=True, cmb_brightness="thermodynamic"
    )
    np.testing.assert_allclose(thermodynamic, pygdsm_with, rtol=0, atol=1e-12)
    rayleigh_jeans = _load("lfsm", frequency, 256, cmb_brightness="rayleigh_jeans")
    # The 0.24 mK (10 MHz) difference of two ~1e5 K maps: float64 spacing.
    spacing = 2 * np.spacing(np.max(np.abs(pygdsm_without)))
    np.testing.assert_allclose(
        rayleigh_jeans - pygdsm_without, _T0 - _rj_cmb(frequency), rtol=0, atol=spacing
    )
    linearized = _load("lfsm", frequency, 256, cmb_brightness="linearized")
    np.testing.assert_allclose(
        linearized - pygdsm_without,
        _T0 - _linearized_cmb(frequency),
        rtol=0,
        atol=spacing,
    )


def test_linearized_is_pygdsm_gsm2016_include_cmb_term():
    """pygdsm's GSM2016 adds ``K_CMB2MJysr(T0, nu)``: in K_RJ that is the
    linearized form, 2.1795 K at 94 GHz, not 2.725 K. Agreement is limited
    by pygdsm's truncated constants (about 4e-6)."""
    pytest.importorskip("pygdsm")
    from pygdsm.gsm16 import K_CMB2MJysr, K_RJ2MJysr

    from radiosim.core.sky.loaders.diffuse import cmb_brightness_k

    for nu in (10e6, 150e6, 1e9, 30e9, 94e9, 300e9):
        pygdsm_term = K_CMB2MJysr(_T0, nu) / K_RJ2MJysr(1.0, nu)
        assert cmb_brightness_k("linearized", nu) == pytest.approx(
            pygdsm_term, rel=1e-5
        )
        assert cmb_brightness_k("linearized", nu) == pytest.approx(
            _linearized_cmb(nu), rel=1e-12
        )
    assert cmb_brightness_k("linearized", 94e9) == pytest.approx(2.1795, abs=1e-4)


@pytest.mark.parametrize(
    ("model", "kwargs", "match"),
    [
        ("gsm2008", {"include_cmb": True}, "'cmb_brightness' is required"),
        ("lfsm", {}, "pygdsm removed the CMB from the lfsm template"),
        ("gsm2008", {"cmb_brightness": "rayleigh_jeans"}, "has no effect"),
        ("gsm2016", {"haslam_spectral_index": -2.6}, "applies only to 'haslam'"),
    ],
)
def test_cmb_brightness_and_index_are_asked_only_where_they_matter(
    model, kwargs, match
):
    from radiosim.core.sky.loaders.diffuse import load_diffuse_sky

    with pytest.raises(ValueError, match=match):
        load_diffuse_sky(
            model=model,
            nside=8,
            frequencies=np.array([150e6]),
            output_frame="galactic",
            precision=PrecisionConfig.double(),
            **kwargs,
        )


def test_a_document_must_state_the_haslam_index_and_cmb_form():
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    base = {"kind": "diffuse_sky", "model": "haslam", "output_frame": "galactic"}
    with pytest.raises(ValidationError, match="haslam_spectral_index"):
        _ = parse_sky_source_config(base)
    stated = parse_sky_source_config(
        {**base, "haslam_spectral_index": -2.55, "cmb_brightness": "rayleigh_jeans"}
    )
    _, kwargs = stated.to_loader_request()
    assert kwargs["haslam_spectral_index"] == -2.55
    assert kwargs["cmb_brightness"] == "rayleigh_jeans"
    with pytest.raises(ValidationError, match="cmb_brightness"):
        _ = parse_sky_source_config(
            {
                "kind": "gsm2008",
                "options": {"output_frame": "icrs", "include_cmb": True},
            }
        )


def _example_recipe_source() -> dict:
    """The ``realistic_foreground`` source of the shipped example config."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[3]
    document = yaml.safe_load(
        (root / "configs" / "realistic_foreground_example.yaml").read_text()
    )
    return next(
        dict(source)
        for source in document["sky_model"]["sources"]
        if source["kind"] == "realistic_foreground"
    )


@pytest.mark.parametrize(
    ("source", "path"),
    [
        (
            {
                "kind": "diffuse_sky",
                "model": "lfsm",
                "output_frame": "galactic",
                "cmb_brightness": "thermodynamic",
            },
            "model",
        ),
        (
            {
                "kind": "lfsm",
                "options": {
                    "output_frame": "galactic",
                    "cmb_brightness": "thermodynamic",
                },
            },
            "kind",
        ),
        ("recipe", "diffuse"),
    ],
    ids=["diffuse_sky", "alias", "recipe"],
)
@pytest.mark.parametrize("start_mhz", [450.0, 100.0])
def test_validate_reports_a_diffuse_model_outside_its_frequency_range(
    tmp_path, source, path, start_mhz
):
    """LFSM is defined from 10 to 408 MHz: observing at 450 MHz is reported by
    the document check, before any setup or data read."""
    from radiosim.io.config import RadioSimConfig, collect_config_issues
    from tests.fixtures.configs import valid_config_mapping

    if source == "recipe":
        source = _example_recipe_source()
        source["diffuse"] = "lfsm"
        source["diffuse_kwargs"].pop("haslam_spectral_index")
    mapping = valid_config_mapping(tmp_path, sky_sources=[source])
    mapping["obs_frequency"]["starting_frequency"] = start_mhz
    config = RadioSimConfig.model_validate(mapping)
    found = [
        issue
        for issue in collect_config_issues(config)
        if issue.code == "diffuse_model_frequency_range"
    ]
    if start_mhz == 100.0:
        assert found == []
        return
    assert [issue.path for issue in found] == [f"sky_model.sources[0].{path}"]
    assert "lfsm is defined from 10 to 408 MHz; 3 observation channels" in (
        found[0].message
    )
