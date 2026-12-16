"""The diffuse loaders' output frame and the HEALPix frame conversion (D25).

pygdsm and PySM3 write their maps on Galactic HEALPix pixels. The loaders take
a required ``output_frame``: ``galactic`` keeps those pixels and only averages
them down; ``icrs`` rotates the map into ICRS at a working NSIDE (the model's
native NSIDE by default) and then averages down. The rotation is astropy's
Galactic-to-ICRS transform, by pixel for Stokes I and by spin-2 harmonics for
Q/U. ``convert_healpix_frame`` does the same rotation for a loaded map.

Oracles, independent of the code under test:

* astropy's own ``SkyCoord`` frame transform, applied to pixel centres (never
  the rotation matrix the module builds);
* the native-resolution area average of a Galactic map over each ICRS output
  pixel, from ``SUB**2`` sample points per pixel carried into Galactic by
  ``SkyCoord``;
* the exact spin-2 field of a constant symmetric traceless 3x3 tensor ``A``:
  in any frame ``Q = N.A.N - E.A.E`` and ``U = 2 N.A.E`` on the local IAU
  (North, East) basis, and the same physical field is ``R A R^T`` in a frame
  rotated by ``R``; it is band-limited at l = 2;
* averages over NEST child blocks in place of ``healpy.ud_grade``;
* the Planck law written out here.

The parent commit had no ``output_frame``: it averaged the native map down
to the target NSIDE first and then rotated it with healpy's FK5 (J2000) G->C
matrix, and its polarized PySM3 path rotated Stokes I by harmonics while the
unpolarized one used pixels. Tests that state a parent behaviour fail on it
for that reason; the rest fail on it because the option or function is
absent.
"""

from __future__ import annotations

import inspect
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
import pytest

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.loaders import diffuse as diffuse_module
from radiosim.core.sky.loaders.diffuse import load_diffuse_sky, load_pysm3

EXTENDED = PrecisionConfig.extended()  # float64 maps
NATIVE_NSIDE = 128
OUT_NSIDE = 16
FREQ = np.array([150e6])


# --------------------------------------------------------------------------- #
# Independent geometry
# --------------------------------------------------------------------------- #


def _skycoord() -> Any:
    from astropy.coordinates import SkyCoord

    return SkyCoord


def _icrs_centres_in_galactic(
    nside: int, *, nest: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """(colatitude, longitude) in Galactic of every ICRS pixel centre."""
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), nest=nest)
    galactic = _skycoord()(
        ra=phi, dec=np.pi / 2 - theta, unit="rad", frame="icrs"
    ).galactic
    return np.pi / 2 - galactic.b.rad, galactic.l.rad


def _galactic_centres_in_icrs(nside: int) -> tuple[np.ndarray, np.ndarray]:
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    icrs = _skycoord()(l=phi, b=np.pi / 2 - theta, unit="rad", frame="galactic").icrs
    return np.pi / 2 - icrs.dec.rad, icrs.ra.rad


def _block_average(ring_map: np.ndarray, nside_out: int) -> np.ndarray:
    """Average over the NEST children of each output pixel (no ud_grade)."""
    nside_in = hp.get_nside(ring_map)
    nested = np.asarray(ring_map)[hp.nest2ring(nside_in, np.arange(ring_map.size))]
    per = (nside_in // nside_out) ** 2
    averaged = nested.reshape(-1, per).mean(axis=1)
    return averaged[hp.ring2nest(nside_out, np.arange(hp.nside2npix(nside_out)))]


def _area_average_reference(native: np.ndarray, nside_out: int, sub: int) -> np.ndarray:
    """Area average of the piecewise-constant Galactic ``native`` map over
    each ICRS pixel at ``nside_out``, from ``sub**2`` samples per pixel."""
    nside_native = hp.get_nside(native)
    nsub = nside_out * sub
    theta, phi = hp.pix2ang(nsub, np.arange(hp.nside2npix(nsub)), nest=True)
    galactic = _skycoord()(
        ra=phi, dec=np.pi / 2 - theta, unit="rad", frame="icrs"
    ).galactic
    values = native[
        hp.ang2pix(nside_native, np.pi / 2 - galactic.b.rad, galactic.l.rad)
    ]
    nested = values.reshape(-1, sub * sub).mean(axis=1)
    return nested[hp.ring2nest(nside_out, np.arange(hp.nside2npix(nside_out)))]


def _local_basis(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = vectors
    rho = np.hypot(x, y)
    east = np.array([-y / rho, x / rho, np.zeros_like(x)])
    north = np.array([-z * x / rho, -z * y / rho, rho])
    return north, east


def _tensor_qu(
    tensor: np.ndarray, vectors: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """IAU (Q, U) of the constant tensor field on the local (North, East) basis."""
    north, east = _local_basis(vectors)
    a_north, a_east = tensor @ north, tensor @ east
    q = np.einsum("ij,ij->j", north, a_north) - np.einsum("ij,ij->j", east, a_east)
    u = 2 * np.einsum("ij,ij->j", north, a_east)
    return q, u


def _astropy_rotation(source: Any, target: Any) -> np.ndarray:
    """R with v_target = R v_source, from SkyCoord transforms of three axes."""
    axes = np.eye(3)
    lon = np.arctan2(axes[1], axes[0])
    lat = np.arcsin(axes[2])
    moved = _skycoord()(lon, lat, unit="rad", frame=source).transform_to(target)
    lon_out, lat_out = moved.data.lon.rad, moved.data.lat.rad
    return np.array(
        [
            np.cos(lat_out) * np.cos(lon_out),
            np.cos(lat_out) * np.sin(lon_out),
            np.sin(lat_out),
        ]
    )


def _astropy_galactic_to_icrs() -> np.ndarray:
    """R with v_icrs = R v_gal (astropy)."""
    return _astropy_rotation("galactic", "icrs")


def _tensor() -> np.ndarray:
    rng = np.random.default_rng(11)
    b = rng.normal(size=(3, 3))
    a = b + b.T
    return a - np.trace(a) / 3 * np.eye(3)


def _pixel_vectors(nside: int) -> np.ndarray:
    return np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))))


def _structured_native(nside: int) -> np.ndarray:
    """A Galactic band plus forty compact blobs: sharp enough that the order
    of rotation and averaging matters."""
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    latitude = np.pi / 2 - theta
    values = 20.0 + 200.0 * np.exp(-((latitude / np.radians(3.0)) ** 2) / 2)
    vectors = np.array(hp.ang2vec(theta, phi))
    rng = np.random.default_rng(7)
    for centre in rng.normal(size=(40, 3)):
        centre /= np.linalg.norm(centre)
        distance = np.arccos(np.clip(vectors @ centre, -1.0, 1.0))
        values += 50.0 * np.exp(-((distance / np.radians(1.5)) ** 2) / 2)
    return values


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


@pytest.fixture
def native_map() -> np.ndarray:
    return _structured_native(NATIVE_NSIDE)


@pytest.fixture
def fake_pygdsm(monkeypatch: pytest.MonkeyPatch, native_map: np.ndarray) -> None:
    class _Model:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def generate(self, _freq: float) -> np.ndarray:
            return native_map

    monkeypatch.setattr(diffuse_module, "_resolve_model_class", lambda _p: _Model)
    monkeypatch.setattr(diffuse_module, "require_service", lambda *a, **k: None)


def _install_fake_pysm3(
    monkeypatch: pytest.MonkeyPatch,
    emission: Callable[[int], np.ndarray],
    *,
    max_nside: int,
) -> list[int]:
    """A PySM3 stand-in whose Sky(nside) returns ``emission(nside)`` (K_RJ,
    COSMO Q/U); records the NSIDE each Sky is built at."""
    built: list[int] = []

    class _Emission:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape
            # A Quantity's numbers in its native unit.
            self.value = data

        def to(self, *_args: object, **_kwargs: object) -> _Emission:
            return self

        def __getitem__(self, index: int) -> np.ndarray:
            return self._data[index]

    class _Sky:
        def __init__(self, nside: int, preset_strings: list[str]) -> None:
            built.append(nside)
            self._nside = nside

        def get_emission(self, _freq: object) -> _Emission:
            return _Emission(emission(self._nside))

    units = types.ModuleType("pysm3.units")
    units.Hz = 1.0
    units.K_RJ = object()
    units.cmb_equivalencies = lambda _freq: []
    sky_module = types.ModuleType("pysm3.sky")
    sky_module.PRESET_MODELS = {"s1": {"max_nside": max_nside}, "d1": {}}
    module = types.ModuleType("pysm3")
    module.Sky = _Sky
    module.units = units
    module.sky = sky_module
    monkeypatch.setitem(sys.modules, "pysm3", module)
    monkeypatch.setitem(sys.modules, "pysm3.units", units)
    monkeypatch.setitem(sys.modules, "pysm3.sky", sky_module)
    monkeypatch.setattr(diffuse_module, "require_service", lambda *a, **k: None)
    return built


def _frame_kwargs(loader: Callable[..., Any], frame: str) -> dict[str, str]:
    """``output_frame`` if the loader has it: the parent's loader had none and
    always returned its ICRS route, which the assertions then measure."""
    if "output_frame" in inspect.signature(loader).parameters:
        return {"output_frame": frame}
    return {}


def _load_haslam(nside: int = OUT_NSIDE, **kwargs: Any):
    return load_diffuse_sky(
        model="haslam",
        nside=nside,
        frequencies=FREQ,
        precision=EXTENDED,
        **_haslam_conventions(),
        **kwargs,
    )


def _haslam_conventions() -> dict[str, Any]:
    """pygdsm's own Haslam choices, stated (required since row 73); the
    parent's loader took neither."""
    if "haslam_spectral_index" in inspect.signature(load_diffuse_sky).parameters:
        return {"haslam_spectral_index": -2.6, "cmb_brightness": "thermodynamic"}
    return {}


def _maps(sky: Any, field: str = "maps") -> np.ndarray:
    return np.asarray(getattr(sky.healpix, field)[0], dtype=np.float64)


# --------------------------------------------------------------------------- #
# 1. The pygdsm loader
# --------------------------------------------------------------------------- #


@pytest.mark.usefixtures("fake_pygdsm")
def test_the_icrs_route_matches_the_native_area_average(native_map: np.ndarray) -> None:
    """NSIDE 128 -> 16, against the area average from 32 x 32 samples per
    output pixel: 8.5e-4 rms when rotated at 128 first, 4.0e-2 rms on the
    parent (averaged to 16 first, then rotated)."""
    sky = _load_haslam(**_frame_kwargs(load_diffuse_sky, "icrs"))
    reference = _area_average_reference(native_map, OUT_NSIDE, 32)
    relative = (_maps(sky) - reference) / reference
    assert sky.healpix.coordinate_frame == "icrs"
    assert np.sqrt(np.mean(relative**2)) < 3e-3


@pytest.mark.usefixtures("fake_pygdsm")
def test_the_icrs_route_is_astropys_rotation_at_the_native_nside(
    native_map: np.ndarray,
) -> None:
    """Each ICRS pixel centre at the native NSIDE carried into Galactic by
    astropy's frame transform, the native map read there bilinearly, then
    block-averaged to the output NSIDE. The parent's map differs by up to
    0.32 of a pixel's value."""
    sky = _load_haslam(**_frame_kwargs(load_diffuse_sky, "icrs"))
    colatitude, longitude = _icrs_centres_in_galactic(NATIVE_NSIDE)
    rotated = hp.get_interp_val(native_map, colatitude, longitude)
    expected = _block_average(rotated, OUT_NSIDE)
    np.testing.assert_allclose(_maps(sky), expected, rtol=1e-12, atol=0.0)


@pytest.mark.usefixtures("fake_pygdsm")
def test_the_galactic_route_averages_the_native_pixels_with_no_rotation(
    native_map: np.ndarray,
) -> None:
    sky = _load_haslam(output_frame="galactic")
    assert sky.healpix.coordinate_frame == "galactic"
    np.testing.assert_allclose(
        _maps(sky), _block_average(native_map, OUT_NSIDE), rtol=1e-14, atol=0.0
    )
    assert sky.provenance.notes.endswith(
        "output_frame=galactic, kept Galactic, averaged from working_nside=128"
    )


@pytest.mark.usefixtures("fake_pygdsm")
def test_a_working_nside_sets_where_the_rotation_is_done(
    native_map: np.ndarray,
) -> None:
    sky = _load_haslam(output_frame="icrs", working_nside=32)
    colatitude, longitude = _icrs_centres_in_galactic(32)
    at_32 = hp.get_interp_val(_block_average(native_map, 32), colatitude, longitude)
    np.testing.assert_allclose(
        _maps(sky), _block_average(at_32, OUT_NSIDE), rtol=1e-12, atol=0.0
    )
    assert sky.provenance.notes.endswith(
        "output_frame=icrs, rotated Galactic->ICRS (astropy matrix) at working_nside=32"
    )
    default = _load_haslam(output_frame="icrs")
    assert default.provenance.notes.endswith("working_nside=128")


@pytest.mark.usefixtures("fake_pygdsm")
def test_a_working_nside_below_the_output_is_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    with caplog.at_level(logging.WARNING):
        _ = _load_haslam(output_frame="icrs", working_nside=8)
    (record,) = [r for r in caplog.records if "working_nside 8" in r.getMessage()]
    assert "below the output NSIDE 16" in record.getMessage()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _ = _load_haslam(output_frame="icrs", working_nside=32)
    assert not [r for r in caplog.records if "working_nside" in r.getMessage()]


@pytest.mark.usefixtures("fake_pygdsm")
def test_the_output_frame_is_required_and_checked() -> None:
    with pytest.raises(TypeError, match="output_frame"):
        _ = _load_haslam()
    with pytest.raises(ValueError, match="output_frame must be 'icrs' or 'galactic'"):
        _ = _load_haslam(output_frame="fk5")
    with pytest.raises(ValueError, match="power-of-two"):
        _ = _load_haslam(output_frame="icrs", working_nside=48)


def _rotation_angle(rotation: np.ndarray) -> float:
    """Angle of a 3x3 rotation from its antisymmetric part, well conditioned
    for a small angle (``arccos`` of the trace is not: near 1 its argument
    carries ~100 ulp of rounding)."""
    return float(np.arcsin(np.linalg.norm(rotation - rotation.T) / (2 * np.sqrt(2))))


def test_the_rotation_matrix_is_astropys_icrs_not_healpys_fk5_frame() -> None:
    """healpy's G->C is astropy's Galactic -> FK5 (J2000); the code's matrix is
    Galactic -> ICRS. They differ by astropy's FK5 -> ICRS frame bias,
    1.5356e-7 rad (31.67 mas)."""
    from astropy.coordinates import FK5, ICRS

    from radiosim.core.sky import galactic_to_icrs_matrix

    matrix = galactic_to_icrs_matrix()
    assert np.abs(matrix - _astropy_galactic_to_icrs()).max() < 1e-15
    healpy_matrix = hp.Rotator(coord=["G", "C"]).mat
    to_fk5 = _astropy_rotation("galactic", FK5(equinox="J2000"))
    assert np.abs(healpy_matrix - to_fk5).max() < 1e-15
    bias = _rotation_angle(_astropy_rotation(FK5(equinox="J2000"), ICRS()))
    angle = _rotation_angle(matrix @ healpy_matrix.T)
    assert angle == pytest.approx(bias, rel=1e-6)
    assert angle == pytest.approx(1.5356e-7, rel=1e-4)


# --------------------------------------------------------------------------- #
# 2. The PySM3 loader
# --------------------------------------------------------------------------- #


def _pysm_emission(nside: int) -> np.ndarray:
    """Structured I, and the tensor field's Q/U in COSMO (U_COSMO = -U_IAU)."""
    q, u = _tensor_qu(_tensor(), _pixel_vectors(nside))
    return np.array([_structured_native(nside), q, -u])


def test_pysm3_polarized_and_unpolarized_paths_give_the_same_stokes_i(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parent: the polarized path rotated I by harmonics, the unpolarized one
    by pixels (3.6e-2 rms apart on PySM3 s1 at NSIDE 64)."""
    _ = _install_fake_pysm3(monkeypatch, _pysm_emission, max_nside=32)
    common: dict[str, Any] = {
        "components": "s1",
        "nside": 32,
        "frequencies": FREQ,
        "precision": EXTENDED,
        **_frame_kwargs(load_pysm3, "icrs"),
    }
    polarized = load_pysm3(include_polarization=True, **common)
    scalar = load_pysm3(include_polarization=False, **common)
    np.testing.assert_array_equal(_maps(polarized), _maps(scalar))


def test_pysm3_icrs_polarization_is_the_rotated_tensor_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spin-2 rotation reproduces the exact l = 2 field in ICRS to 1e-10
    of its peak. Parent: 1.5e-7 of the peak, from healpy's FK5 (J2000)
    matrix (1.5356e-7 rad from ICRS)."""
    _ = _install_fake_pysm3(monkeypatch, _pysm_emission, max_nside=32)
    sky = load_pysm3(
        components="s1",
        nside=32,
        frequencies=FREQ,
        include_polarization=True,
        precision=EXTENDED,
        **_frame_kwargs(load_pysm3, "icrs"),
    )
    rotated_tensor = _astropy_galactic_to_icrs() @ _tensor()
    rotated_tensor = rotated_tensor @ _astropy_galactic_to_icrs().T
    q_true, u_true = _tensor_qu(rotated_tensor, _pixel_vectors(32))
    peak = np.hypot(q_true, u_true).max()
    error = np.hypot(_maps(sky, "q_maps") - q_true, _maps(sky, "u_maps") - u_true)
    assert error.max() < 1e-10 * peak
    from radiosim.core.sky.containers import TangentPolarizationFrame

    assert sky.healpix.tangent_polarization_frame == TangentPolarizationFrame.canonical(
        "icrs"
    )


def test_the_q_u_rotation_runs_at_the_documented_band_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``lmax = 3 * nside - 1`` with healpy's pixel weights, as documented; and
    the documented accuracy for structure up to l = 5: this tensor field times
    ``(a.n)**3``, analytic in both frames, comes back to 7.1e-4 of its peak at
    NSIDE 64 (the documented range over 20 such fields is 5.4e-4 median,
    2.2e-3 at worst)."""
    from radiosim.core.sky import rotate_linear_polarization
    from radiosim.core.sky.operations import frame_conversion
    from radiosim.core.sky.support.healpy import _healpy

    calls: list[dict[str, Any]] = []
    # Patch the module the code's lazy proxy forwards to, not this file's
    # ``healpy`` import: a test that pops ``sys.modules["healpy"]`` and resets
    # the proxy's cache leaves the two as different module objects in a worker.
    healpy_in_use = _healpy()
    real_map2alm = healpy_in_use.map2alm

    def recording(maps: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return real_map2alm(maps, **kwargs)

    monkeypatch.setattr(healpy_in_use, "map2alm", recording)
    assert frame_conversion.hp.map2alm is recording
    vectors = _pixel_vectors(64)
    direction = np.array([0.3, -0.5, 0.81])
    direction /= np.linalg.norm(direction)
    q_in, u_in = _tensor_qu(_tensor(), vectors)
    weight = (direction @ vectors) ** 3
    to_icrs = _astropy_galactic_to_icrs()
    q_out, u_out = rotate_linear_polarization(
        np.zeros_like(q_in), q_in * weight, u_in * weight, to_icrs
    )
    (call,) = calls
    assert call["lmax"] == 3 * 64 - 1 and call["use_pixel_weights"] is True
    q_true, u_true = _tensor_qu(to_icrs @ _tensor() @ to_icrs.T, vectors)
    weight_true = ((to_icrs @ direction) @ vectors) ** 3
    q_true, u_true = q_true * weight_true, u_true * weight_true
    error = np.hypot(q_out - q_true, u_out - u_true).max()
    assert error < 1e-3 * np.hypot(q_true, u_true).max()


def test_pysm3_galactic_route_keeps_galactic_pixels_and_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = _install_fake_pysm3(monkeypatch, _pysm_emission, max_nside=64)
    sky = load_pysm3(
        components="s1",
        nside=32,
        frequencies=FREQ,
        include_polarization=True,
        output_frame="galactic",
        precision=EXTENDED,
    )
    assert built == [64]  # the preset's native NSIDE
    assert sky.healpix.coordinate_frame == "galactic"
    q_native, u_native = _tensor_qu(_tensor(), _pixel_vectors(64))
    np.testing.assert_allclose(
        _maps(sky, "q_maps"), _block_average(q_native, 32), rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        _maps(sky, "u_maps"), _block_average(u_native, 32), rtol=0, atol=1e-14
    )
    from radiosim.core.sky.containers import TangentPolarizationFrame

    assert sky.healpix.tangent_polarization_frame == TangentPolarizationFrame.canonical(
        "galactic"
    )


def test_pysm3_works_at_the_presets_native_nside_unless_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = _install_fake_pysm3(monkeypatch, _pysm_emission, max_nside=64)
    common: dict[str, Any] = {"nside": 16, "frequencies": FREQ, "precision": EXTENDED}
    _ = load_pysm3(components="s1", output_frame="icrs", **common)
    _ = load_pysm3(components=["s1", "d1"], output_frame="icrs", **common)
    _ = load_pysm3(components="s1", output_frame="icrs", working_nside=32, **common)
    # s1 declares 64; d1 declares none, which PySM3 takes as 512.
    assert built == [64, 512, 32]


# --------------------------------------------------------------------------- #
# 3. convert_healpix_frame
# --------------------------------------------------------------------------- #


def _model(
    frame: str,
    i_map: np.ndarray,
    q_map: np.ndarray | None = None,
    u_map: np.ndarray | None = None,
    *,
    brightness_conversion: str = "rayleigh-jeans",
    ordering: str = "ring",
):
    from radiosim.core.sky.containers import TangentPolarizationFrame
    from radiosim.core.sky.containers._polarization_materialization import (
        complete_model_native_identity,
    )
    from radiosim.core.sky.containers.healpix import HealpixData
    from radiosim.core.sky.containers.model import SkyModel

    def stack(row: np.ndarray | None) -> np.ndarray | None:
        if row is None:
            return None
        if ordering == "nest":
            row = hp.reorder(row, r2n=True)
        return np.asarray(row, dtype=np.float64)[None, :]

    healpix = HealpixData(
        maps=stack(i_map),
        q_maps=stack(q_map),
        u_maps=stack(u_map),
        frequencies=FREQ,
        nside=hp.get_nside(i_map),
        coordinate_frame=frame,
        ordering=ordering,
    )
    model = SkyModel(
        healpix=healpix,
        brightness_conversion=brightness_conversion,
        precision=EXTENDED,
    )
    if q_map is None:
        return model
    return complete_model_native_identity(
        model,
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical(frame),
    )


def test_converting_a_galactic_map_rotates_i_by_astropys_transform() -> None:
    from radiosim.core.sky import convert_healpix_frame

    galactic_map = _structured_native(64)
    converted = convert_healpix_frame(_model("galactic", galactic_map), "icrs")
    colatitude, longitude = _icrs_centres_in_galactic(64)
    expected = hp.get_interp_val(galactic_map, colatitude, longitude)
    assert converted.healpix.coordinate_frame == "icrs"
    np.testing.assert_allclose(_maps(converted), expected, rtol=1e-12, atol=0.0)
    assert "frame converted galactic->icrs at working_nside=64" in (
        converted.provenance.notes or ""
    )


def test_converting_back_to_galactic_rotates_by_the_inverse() -> None:
    from radiosim.core.sky import convert_healpix_frame

    icrs_map = _structured_native(64)
    converted = convert_healpix_frame(_model("icrs", icrs_map), "galactic")
    colatitude, longitude = _galactic_centres_in_icrs(64)
    expected = hp.get_interp_val(icrs_map, colatitude, longitude)
    assert converted.healpix.coordinate_frame == "galactic"
    np.testing.assert_allclose(_maps(converted), expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("source", "target"), [("galactic", "icrs"), ("icrs", "galactic")]
)
def test_converting_polarization_is_the_spin_2_rotation_of_the_field(
    source: str, target: str
) -> None:
    from radiosim.core.sky import convert_healpix_frame
    from radiosim.core.sky.containers import TangentPolarizationFrame

    to_icrs = _astropy_galactic_to_icrs()
    rotation = to_icrs if source == "galactic" else to_icrs.T
    vectors = _pixel_vectors(32)
    q_in, u_in = _tensor_qu(_tensor(), vectors)
    model = _model(source, np.full(q_in.size, 10.0), q_in, u_in)
    converted = convert_healpix_frame(model, target)
    q_true, u_true = _tensor_qu(rotation @ _tensor() @ rotation.T, vectors)
    error = np.hypot(
        _maps(converted, "q_maps") - q_true, _maps(converted, "u_maps") - u_true
    )
    assert error.max() < 1e-10 * np.hypot(q_true, u_true).max()
    healpix = converted.healpix
    assert healpix.tangent_polarization_frame == TangentPolarizationFrame.canonical(
        target
    )
    assert healpix.polarization_materialization is not None


def test_a_nested_map_is_converted_and_stays_nested() -> None:
    from radiosim.core.sky import convert_healpix_frame

    ring_map = _structured_native(32)
    converted = convert_healpix_frame(
        _model("galactic", ring_map, ordering="nest"), "icrs"
    )
    colatitude, longitude = _icrs_centres_in_galactic(32)
    expected_ring = hp.get_interp_val(ring_map, colatitude, longitude)
    assert converted.healpix.ordering == "nest"
    np.testing.assert_allclose(
        _maps(converted), hp.reorder(expected_ring, r2n=True), rtol=1e-12, atol=0.0
    )


def _planck_intensity(temperature: np.ndarray, frequency: float) -> np.ndarray:
    h, k, c = 6.62607015e-34, 1.380649e-23, 299792458.0
    return 2 * h * frequency**3 / c**2 / np.expm1(h * frequency / (k * temperature))


def _planck_temperature(intensity: np.ndarray, frequency: float) -> np.ndarray:
    h, k, c = 6.62607015e-34, 1.380649e-23, 299792458.0
    return h * frequency / (k * np.log1p(2 * h * frequency**3 / (c**2 * intensity)))


def test_a_planck_map_is_rotated_in_intensity() -> None:
    from radiosim.core.sky import convert_healpix_frame

    galactic_map = _structured_native(32)
    converted = convert_healpix_frame(
        _model("galactic", galactic_map, brightness_conversion="planck"), "icrs"
    )
    colatitude, longitude = _icrs_centres_in_galactic(32)
    intensity = hp.get_interp_val(
        _planck_intensity(galactic_map, FREQ[0]), colatitude, longitude
    )
    np.testing.assert_allclose(
        _maps(converted), _planck_temperature(intensity, FREQ[0]), rtol=1e-10, atol=0
    )


def test_conversion_refuses_a_cropped_map_and_keeps_a_same_frame_map() -> None:
    from radiosim.core.sky import SkyRegion, convert_healpix_frame
    from radiosim.core.sky.loaders._healpix_builder import (
        build_healpix_from_stokes_cube,
    )

    model = _model("icrs", _structured_native(16))
    assert convert_healpix_frame(model, "icrs") is model
    cropped = build_healpix_from_stokes_cube(
        stokes_rows=iter([(_structured_native(16),)]),
        nside=16,
        frequencies=FREQ,
        coordinate_frame="galactic",
        region=SkyRegion.sky_circle(180.0, -30.0, 20.0),
        precision=EXTENDED,
    )
    with pytest.raises(ValueError, match="dense full-sky map"):
        _ = convert_healpix_frame(model.replace(healpix=cropped), "icrs")
    with pytest.raises(ValueError, match="'icrs' or 'galactic'"):
        _ = convert_healpix_frame(model, "fk5")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# 4. Documents and the recipe
# --------------------------------------------------------------------------- #


def test_every_diffuse_document_must_choose_the_frame() -> None:
    from pydantic import ValidationError

    from radiosim.io.config import parse_sky_source_config

    for document in (
        {"kind": "diffuse_sky", "model": "haslam"},
        {"kind": "pysm3"},
        {"kind": "haslam", "options": {"nside": 16}},
        {"kind": "gsm2016"},
        {
            "kind": "realistic_foreground",
            "bright_catalogs": "test_sources",
        },
    ):
        with pytest.raises(ValidationError, match="output_frame"):
            _ = parse_sky_source_config(document)
    with pytest.raises(ValidationError):
        _ = parse_sky_source_config(
            {"kind": "haslam", "options": {"output_frame": "fk5"}}
        )
    with pytest.raises(ValidationError, match="power of two"):
        _ = parse_sky_source_config(
            {"kind": "diffuse_sky", "output_frame": "icrs", "working_nside": 48}
        )
    _, kwargs = parse_sky_source_config(
        {"kind": "pysm3", "output_frame": "galactic", "working_nside": 256}
    ).to_loader_request()
    assert kwargs["output_frame"] == "galactic" and kwargs["working_nside"] == 256


@pytest.mark.parametrize(
    ("sources", "conflict"),
    [
        (
            [
                {
                    "kind": "haslam",
                    "options": {
                        "output_frame": "galactic",
                        "haslam_spectral_index": -2.6,
                        "cmb_brightness": "thermodynamic",
                    },
                },
                {
                    "kind": "diffuse_sky",
                    "model": "lfsm",
                    "output_frame": "icrs",
                    "cmb_brightness": "thermodynamic",
                },
            ],
            True,
        ),
        (
            [
                {"kind": "pysm3", "output_frame": "galactic"},
                {"kind": "test_sources", "representation": "healpix_map"},
            ],
            True,
        ),
        (
            [
                {
                    "kind": "haslam",
                    "options": {
                        "output_frame": "galactic",
                        "haslam_spectral_index": -2.6,
                        "cmb_brightness": "thermodynamic",
                    },
                },
                {"kind": "pysm3", "output_frame": "galactic"},
                {"kind": "test_sources"},
            ],
            False,
        ),
    ],
    ids=["two-diffuse", "diffuse-and-icrs-map", "one-frame-and-points"],
)
def test_sources_in_two_frames_are_refused_before_loading(
    tmp_path: Path, sources: list[dict[str, Any]], conflict: bool
) -> None:
    """Parent: accepted, then ``prepare_sky_model`` refused the sum after
    every map had been loaded."""
    from pydantic import ValidationError

    from radiosim.io.config import RadioSimConfig
    from tests.fixtures.configs import valid_config_mapping

    mapping = valid_config_mapping(
        tmp_path,
        sky_sources=sources,
        visibility={"sky_representation": "healpix_map", "pixel_sum_accuracy": 0.01},
    )
    if conflict:
        with pytest.raises(ValidationError, match="different coordinate frames"):
            _ = RadioSimConfig.model_validate(mapping)
    else:
        _ = RadioSimConfig.model_validate(mapping)


def test_polarized_points_into_a_polarized_galactic_map_are_reported(
    tmp_path: Path,
) -> None:
    from radiosim.io.config import RadioSimConfig, collect_config_issues
    from tests.fixtures.configs import valid_config_mapping, visibility_section

    def issues(representation: str, frame: str) -> list[str]:
        mapping = valid_config_mapping(
            tmp_path,
            sky_sources=[
                {
                    "kind": "pysm3",
                    "include_polarization": True,
                    "output_frame": frame,
                },
                {
                    "kind": "test_sources",
                    "num_sources": 2,
                    "polarization_fraction": 0.2,
                },
            ],
            visibility=visibility_section(representation),
        )
        config = RadioSimConfig.model_validate(mapping)
        return [issue.code for issue in collect_config_issues(config)]

    assert "healpix_frame_polarized_binning" in issues("healpix_map", "galactic")
    assert "healpix_frame_polarized_binning" not in issues("healpix_map", "icrs")
    assert "healpix_frame_polarized_binning" not in issues("hybrid", "galactic")


@pytest.mark.usefixtures("fake_pygdsm")
def test_the_recipe_bins_its_catalog_into_a_galactic_map() -> None:
    """One 50 Jy test source at (RA, Dec) = (10, -30) lands in the Galactic
    pixel astropy puts it in."""
    from radiosim.core.sky import realistic_foreground_sky

    common: dict[str, Any] = {
        "bright_catalogs": "test_sources",
        "bright_catalog_kwargs": {
            "num_sources": 1,
            "flux_min": 50.0,
            "flux_max": 50.0,
            "dec_deg": -30.0,
            "dec_range_deg": 0.0,
            "reference_frequency_hz": 200e6,
        },
        "bright_catalog_flux_min_jy": 50.0,
        "bright_catalog_spectral_index_range": (0.0, 0.0),
        "frequencies": FREQ,
        "nside": OUT_NSIDE,
        "precision": EXTENDED,
    }
    # The floor must reach down to the template's cut (row 49), so the haslam
    # template is declared cut at the source's 50 Jy at 200 MHz, where the flat
    # source is kept; the map's values do not depend on that declaration.
    from radiosim.core.sky.loaders.diffuse import declared_diffuse_provenance

    declared = declared_diffuse_provenance("haslam")
    assert declared is not None
    provenance = declared.replace(
        source_subtraction_threshold_jy=50.0, source_subtraction_freq_hz=200e6
    )
    with pytest.raises(ValueError, match="needs an output frame"):
        _ = realistic_foreground_sky(
            diffuse_kwargs={"provenance": provenance}, **common
        )
    sky = realistic_foreground_sky(
        diffuse_kwargs={
            "output_frame": "galactic",
            "provenance": provenance,
            **_haslam_conventions(),
        },
        **common,
    )
    diffuse = _load_haslam(output_frame="galactic")
    excess = _maps(sky) - _maps(diffuse)
    (pixel,) = np.flatnonzero(np.abs(excess) > 1e-9)
    from radiosim.core.sky import load_test_sources

    source = load_test_sources(
        num_sources=1,
        flux_min=50.0,
        flux_max=50.0,
        dec_deg=-30.0,
        dec_range_deg=0.0,
        reference_frequency_hz=200e6,
        precision=EXTENDED,
    ).point
    galactic = _skycoord()(
        ra=source.ra_rad, dec=source.dec_rad, unit="rad", frame="icrs"
    ).galactic
    assert sky.healpix.coordinate_frame == "galactic"
    assert pixel == hp.ang2pix(
        OUT_NSIDE, np.pi / 2 - galactic.b.rad[0], galactic.l.rad[0]
    )
