"""skyh5 conventions (fix 67, owner decisions D04 and D11).

D04: Stokes U in every skyh5 file is IAU North through East in the file
frame's (North, East) basis, on every export route; all three readers honour
RadioSim's native record; the retired ``-U`` native profile is refused; every
file records the convention and the pyradiosky version.

D11: a skyh5 file's kelvin are Rayleigh-Jeans; ``planck`` holds Stokes I as the
Planck temperature of the same intensity; a Planck map is saved as the
Rayleigh-Jeans temperature of the same intensity and its label restored by
``load_skyh5``; exactly-zero Q/U/V rows are dropped; ``file_temperature_law``
reads thermodynamic or K_CMB files.

Oracles are independent of the code under test: pyradiosky models built
directly from literals, pyradiosky's own ``coherency_calc``, the Planck law
evaluated and inverted in 50-digit ``mpmath`` arithmetic, and astropy's
``thermodynamic_temperature`` and ``brightness_temperature`` equivalencies.
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import astropy.units as u
import h5py
import healpy as hpy
import mpmath
import numpy as np
import pyradiosky
import pytest
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.containers._native_interchange import (
    RetiredNativeProfileError,
)
from radiosim.core.sky.containers._polarization_materialization import (
    complete_model_native_identity,
)
from radiosim.core.sky.containers.constants import BrightnessConversion
from radiosim.core.sky.containers.healpix import HealpixData
from radiosim.core.sky.containers.model import SkyModel
from radiosim.core.sky.containers.point import TangentPolarizationFrame
from radiosim.core.sky.io import load_skyh5, save_skyh5
from radiosim.core.sky.loaders.pyradiosky import load_pyradiosky_file
from radiosim.core.sky.loaders.skyh5_multifile import load_skyh5_multifile
from radiosim.core.sky.operations.factories import create_from_arrays
from radiosim.io.config import PyradioskyFileSourceConfig, Skyh5MultifileSourceConfig

DOUBLE = PrecisionConfig.double()
ATTRIBUTE = "radiosim_skyh5_conventions"
NATIVE = "radiosim_polarization_materialization"

# Exact SI (2019) constants, as decimal strings for mpmath.
_H = mpmath.mpf("6.62607015e-34")
_K = mpmath.mpf("1.380649e-23")
_C = mpmath.mpf(299792458)
mpmath.mp.dps = 50


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _plain_model(freqs: list[float], nside: int = 2) -> SkyModel:
    """A polarized ICRS map (I, Q, U, V = 1, 0.3, 0.5, 0.1 times a ramp)."""
    npix = 12 * nside * nside
    n = len(freqs)
    i_maps = 1.0 + np.arange(n * npix, dtype=np.float64).reshape(n, npix) / 100.0
    healpix = HealpixData(
        maps=i_maps,
        q_maps=0.3 * i_maps,
        u_maps=0.5 * i_maps,
        v_maps=0.1 * i_maps,
        frequencies=np.asarray(freqs, dtype=np.float64),
        nside=nside,
        hpx_inds=np.arange(npix, dtype="<i8"),
        i_brightness_conversion="rayleigh-jeans",
    )
    return SkyModel(
        healpix=healpix,
        precision=DOUBLE,
        brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
    )


def _native_model(freqs: list[float], nside: int = 2) -> SkyModel:
    """The same map with the canonical native identity attached."""
    return complete_model_native_identity(
        _plain_model(freqs, nside),
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical("icrs"),
    )


def _write_foreign(
    path: Path,
    stokes: np.ndarray,
    freqs: np.ndarray,
    *,
    nside: int = 2,
    unit: Any = u.K,
) -> str:
    """Write a HEALPix file with pyradiosky directly (no RadioSim code)."""
    npix = 12 * nside * nside
    pyradiosky.SkyModel(
        nside=nside,
        hpx_inds=np.arange(npix),
        hpx_order="ring",
        stokes=stokes * unit,
        spectral_type="full",
        freq_array=np.asarray(freqs, dtype=np.float64) * u.Hz,
        component_type="healpix",
        frame="icrs",
    ).write_skyh5(str(path))
    return str(path)


def _record(path: str) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        return json.loads(handle.attrs[ATTRIBUTE])


def _stored_stokes(path: str) -> np.ndarray:
    return np.asarray(pyradiosky.SkyModel.from_file(path).stokes.value)


def _planck_from_rj(t_rj: float, nu: float) -> float:
    """T with B_nu(T) equal to the Rayleigh-Jeans intensity of ``t_rj``."""
    t_rj_m, nu_m = mpmath.mpf(t_rj), mpmath.mpf(nu)
    intensity = 2 * _K * nu_m**2 * t_rj_m / _C**2

    def residual(t: Any) -> Any:
        return 2 * _H * nu_m**3 / _C**2 / mpmath.expm1(_H * nu_m / (_K * t)) - intensity

    return float(mpmath.findroot(residual, t_rj_m + _H * nu_m / (2 * _K)))


def _rj_from_planck(t_planck: float, nu: float) -> float:
    """Rayleigh-Jeans temperature of the intensity B_nu(t_planck)."""
    t_m, nu_m = mpmath.mpf(t_planck), mpmath.mpf(nu)
    intensity = 2 * _H * nu_m**3 / _C**2 / mpmath.expm1(_H * nu_m / (_K * t_m))
    return float(intensity * _C**2 / (2 * _K * nu_m**2))


def _assert_ulps(actual: np.ndarray, expected: np.ndarray, ulps: int) -> None:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    spacing = np.spacing(np.abs(expected))
    worst = float(np.max(np.abs(actual - expected) / spacing))
    assert worst <= ulps, f"{worst} ulp"


# --------------------------------------------------------------------------- #
# D04: the U convention on every route
# --------------------------------------------------------------------------- #


def test_every_route_writes_the_conventions_record(tmp_path: Path) -> None:
    point = create_from_arrays(
        ra_rad=np.array([0.1]),
        dec_rad=np.array([-0.4]),
        flux=np.array([2.0]),
        spectral_index=np.array([-0.7]),
        stokes_q=np.array([0.3]),
        stokes_u=np.array([0.5]),
        stokes_v=np.array([0.1]),
        ref_freq=np.array([150e6]),
        precision=DOUBLE,
    )
    raw = _plain_model([150e6])
    native = _native_model([150e6])
    for name, sky in (("point", point), ("raw", raw), ("native", native)):
        path = str(tmp_path / f"{name}.skyh5")
        save_skyh5(sky, path)
        assert _record(path) == {
            "schema_version": "radiosim.skyh5-conventions.v1",
            "stokes_u": "iau_north_through_east",
            "tangent_basis": "file_frame_north_east",
            "validated_pyradiosky_version": "1.1.0",
            "writer_pyradiosky_version": pyradiosky.__version__,
            "stored_kelvin": "rayleigh_jeans",
            "brightness_conversion": "rayleigh-jeans",
        }, name


def test_native_and_raw_routes_store_the_same_iau_u(tmp_path: Path) -> None:
    native = _native_model([150e6, 100e6])
    owner = native.healpix
    assert owner is not None and owner.u_maps is not None
    raw = _plain_model([150e6, 100e6])
    save_skyh5(native, str(tmp_path / "native.skyh5"))
    save_skyh5(raw, str(tmp_path / "raw.skyh5"))
    stored_native = _stored_stokes(str(tmp_path / "native.skyh5"))
    stored_raw = _stored_stokes(str(tmp_path / "raw.skyh5"))
    np.testing.assert_array_equal(stored_native, stored_raw)
    # Both files hold the channels ascending: 100 MHz is owner channel 1.
    np.testing.assert_array_equal(stored_native[2, 0], owner.u_maps[1])
    np.testing.assert_array_equal(stored_native[2, 1], owner.u_maps[0])


def _transit_time(location: EarthLocation, ra_deg: float) -> Time:
    t = Time("2025-01-01T00:00:00", scale="utc", location=location)
    for _ in range(4):
        hour_angle = (t.sidereal_time("apparent").deg - ra_deg + 180.0) % 360.0 - 180.0
        t = t - (hour_angle / 360.0) * 0.99726958 * u.day
    return t


def _local_coherency(psky: Any, time: Time, location: EarthLocation, pix: int) -> Any:
    psky.update_positions(time, location)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        local = psky.coherency_calc()
    above = list(np.nonzero(psky.above_horizon)[0])
    return np.asarray(local[:, :, 0, above.index(pix)].value)


def test_pyradiosky_coherency_reads_native_u_as_iau(tmp_path: Path) -> None:
    """Physical oracle: pyradiosky's own alt/az coherency of a native file.

    The file must give the coherency of a pyradiosky model built directly
    from the IAU Stokes literal, and near the local meridian the off-diagonal
    term must be ``(U - iV) / 2`` with IAU ``U``: an order-one sign error
    would move it by ``U``. The pixel is at azimuth 0.72 deg, altitude
    64.1 deg (the transit search compares apparent sidereal time with the
    ICRS right ascension, which precession and nutation since J2000 shift by
    0.32 deg). Measured there, pyradiosky rotates the ICRS (North, East) basis
    by 0.503 deg: the 0.622 deg parallactic angle at that hour angle less the
    0.123 deg position angle of the pole of date (0.500 deg summed).
    """
    nside, i, q, uu, v = 8, 1.0, 0.3, 0.5, 0.1
    npix = 12 * nside * nside
    healpix = HealpixData(
        maps=np.full((1, npix), i),
        q_maps=np.full((1, npix), q),
        u_maps=np.full((1, npix), uu),
        v_maps=np.full((1, npix), v),
        frequencies=np.array([150e6]),
        nside=nside,
        hpx_inds=np.arange(npix, dtype="<i8"),
        i_brightness_conversion="rayleigh-jeans",
    )
    sky = complete_model_native_identity(
        SkyModel(
            healpix=healpix,
            precision=DOUBLE,
            brightness_conversion=BrightnessConversion.RAYLEIGH_JEANS,
        ),
        source_profile="radiosim_ne_iau_v1",
        tangent_frame=TangentPolarizationFrame.canonical("icrs"),
    )
    path = str(tmp_path / "native.skyh5")
    save_skyh5(sky, path)
    with h5py.File(path, "r") as handle:
        assert NATIVE in handle.attrs

    location = EarthLocation.from_geodetic(
        21.4283 * u.deg, -30.7215 * u.deg, 1051.69 * u.m
    )
    ra, dec = hpy.pix2ang(nside, np.arange(npix), lonlat=True)
    pix = int(
        np.nonzero((np.abs(dec + 4.78) < 0.01) & (np.abs(ra - 123.75) < 0.01))[0][0]
    )
    time = _transit_time(location, float(ra[pix]))
    altaz = SkyCoord(ra=ra[pix] * u.deg, dec=dec[pix] * u.deg).transform_to(
        AltAz(obstime=time, location=location)
    )
    assert altaz.alt.deg > 60 and min(altaz.az.deg, 360 - altaz.az.deg) < 1.0

    stokes = np.zeros((4, 1, npix))
    stokes[:, 0, :] = np.array([i, q, uu, v])[:, None]
    direct = pyradiosky.SkyModel(
        nside=nside,
        hpx_inds=np.arange(npix),
        hpx_order="ring",
        stokes=stokes * u.K,
        spectral_type="full",
        freq_array=np.array([150e6]) * u.Hz,
        component_type="healpix",
        frame="icrs",
    )
    from_file = _local_coherency(
        pyradiosky.SkyModel.from_file(path), time, location, pix
    )
    from_literal = _local_coherency(direct, time, location, pix)
    np.testing.assert_allclose(from_file, from_literal, rtol=0, atol=1e-15)
    closed = 0.5 * np.array([[i + q, uu - 1j * v], [uu + 1j * v, i - q]])
    # |P| = 0.583; a basis rotation of at most 1 deg moves U by at most 0.021
    # (0.503 deg here gives Re C01 = 0.2473).
    assert abs(from_file[0, 1] - closed[0, 1]) < 0.021
    assert abs(from_file[0, 1].imag - closed[0, 1].imag) < 1e-15


@pytest.mark.parametrize("loader", ["pyradiosky_file", "skyh5_multifile"])
def test_yaml_loaders_honour_the_native_record(tmp_path: Path, loader: str) -> None:
    if loader == "pyradiosky_file":
        sky = _native_model([150e6, 100e6])
        path = str(tmp_path / "native.skyh5")
        save_skyh5(sky, path)
        loaded = load_pyradiosky_file(path, precision=DOUBLE)
        reference = load_skyh5(path, precision=DOUBLE)
        expected = sky.healpix
    else:
        paths = []
        for index, freq in enumerate((100e6, 150e6)):
            path = str(tmp_path / f"chan{index}.skyh5")
            save_skyh5(_native_model([freq]), path)
            paths.append(path)
        loaded = load_skyh5_multifile(filenames=paths[::-1], precision=DOUBLE)
        reference = None
        # Every one-channel file holds the same ramp; the cube stacks it.
        single = _plain_model([100e6]).healpix
        assert single is not None
        expected = HealpixData(
            maps=np.vstack([single.maps, single.maps]),
            q_maps=np.vstack([single.q_maps, single.q_maps]),  # type: ignore[list-item]
            u_maps=np.vstack([single.u_maps, single.u_maps]),  # type: ignore[list-item]
            v_maps=np.vstack([single.v_maps, single.v_maps]),  # type: ignore[list-item]
            frequencies=np.array([100e6, 150e6]),
            nside=2,
            i_brightness_conversion="rayleigh-jeans",
        )
    got = loaded.healpix
    assert got is not None and expected is not None
    assert got.u_maps is not None and expected.u_maps is not None
    np.testing.assert_array_equal(got.frequencies, expected.frequencies)
    np.testing.assert_array_equal(got.u_maps, expected.u_maps)
    np.testing.assert_array_equal(got.maps, expected.maps)
    assert got.tangent_polarization_frame == TangentPolarizationFrame.canonical("icrs")
    assert got.polarization_materialization is not None
    if reference is not None:
        assert reference.healpix is not None
        assert (
            got.polarization_materialization
            == reference.healpix.polarization_materialization
        )


def test_pyradiosky_file_carries_the_native_frame_through_loader_options(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "native.skyh5")
    save_skyh5(_native_model([150e6, 100e6]), path)
    for kwargs in (
        {"frequencies": np.array([100e6, 150e6])},
        {"precision": PrecisionConfig.single()},
        {"brightness_conversion": "planck"},
    ):
        call: dict[str, Any] = {"precision": DOUBLE, **kwargs}
        healpix = load_pyradiosky_file(path, **call).healpix
        assert healpix is not None and healpix.u_maps is not None
        assert healpix.tangent_polarization_frame == TangentPolarizationFrame.canonical(
            "icrs"
        )
        assert healpix.polarization_materialization is not None
        if "frequencies" in kwargs:
            np.testing.assert_array_equal(healpix.frequencies, [100e6, 150e6])
        else:
            np.testing.assert_array_equal(healpix.frequencies, [150e6, 100e6])
        assert healpix.u_maps[0, 0] > 0


def _retire(path: str) -> None:
    """Rewrite a native file as the retired profile wrote it (U negated)."""
    with h5py.File(path, "a") as handle:
        text = handle.attrs[NATIVE]
        handle.attrs[NATIVE] = text.replace(
            "pyradiosky_1_1_0_file_ne_iau_v2", "pyradiosky_1_1_0_theta_phi_v1"
        ).replace("radiosim-native-skyh5-v2", "radiosim-native-skyh5-v1")
        stokes = handle["Data/stokes"]
        stokes[2] = -stokes[2][()]


@pytest.mark.parametrize("reader", ["load_skyh5", "pyradiosky_file", "skyh5_multifile"])
def test_retired_native_profile_is_refused_by_every_reader(
    tmp_path: Path, reader: str
) -> None:
    path = str(tmp_path / "old.skyh5")
    save_skyh5(_native_model([150e6]), path)
    _retire(path)
    call = {
        "load_skyh5": lambda: load_skyh5(path, precision=DOUBLE),
        "pyradiosky_file": lambda: load_pyradiosky_file(path, precision=DOUBLE),
        "skyh5_multifile": lambda: load_skyh5_multifile(
            filenames=[path], precision=DOUBLE
        ),
    }[reader]
    with pytest.raises(
        RetiredNativeProfileError, match="pyradiosky_1_1_0_theta_phi_v1"
    ):
        call()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("stokes_u", "iau_north_through_west"),
        ("tangent_basis", "theta_phi"),
        ("validated_pyradiosky_version", "1.2.0"),
        ("stored_kelvin", "planck"),
        ("schema_version", "radiosim.skyh5-conventions.v2"),
    ],
)
@pytest.mark.parametrize("reader", ["load_skyh5", "pyradiosky_file", "skyh5_multifile"])
def test_a_record_this_build_does_not_read_is_refused(
    tmp_path: Path, key: str, value: str, reader: str
) -> None:
    stokes = np.ones((4, 1, 48))
    path = _write_foreign(tmp_path / "f.skyh5", stokes, np.array([150e6]))
    sky = load_pyradiosky_file(path, precision=DOUBLE)
    saved = str(tmp_path / "saved.skyh5")
    save_skyh5(sky, saved)
    with h5py.File(saved, "a") as handle:
        record = json.loads(handle.attrs[ATTRIBUTE])
        record[key] = value
        handle.attrs[ATTRIBUTE] = json.dumps(record)
    call = {
        "load_skyh5": lambda: load_skyh5(saved, precision=DOUBLE),
        "pyradiosky_file": lambda: load_pyradiosky_file(saved, precision=DOUBLE),
        "skyh5_multifile": lambda: load_skyh5_multifile(
            filenames=[saved], precision=DOUBLE
        ),
    }[reader]
    with pytest.raises(ValueError, match=f"{ATTRIBUTE} states {key}="):
        call()


# --------------------------------------------------------------------------- #
# D11: temperature laws
# --------------------------------------------------------------------------- #

_FREQS = np.array([50e6, 150e6, 1.4e9])
_TEMPS = np.array([0.02, 3.0, 250.0])


def _law_cube(npix: int = 48) -> np.ndarray:
    """Positive I per (channel, pixel); signed Q/U/V."""
    rng = np.random.default_rng(67)
    stokes = np.empty((4, _FREQS.size, npix))
    stokes[0] = np.repeat(_TEMPS, npix // _TEMPS.size)[None, :] * (
        1.0 + rng.random((_FREQS.size, npix))
    )
    stokes[1:] = rng.normal(0.0, 0.01, (3, _FREQS.size, npix))
    return stokes


def _load(path: str, loader: str, **kwargs: Any) -> SkyModel:
    if loader == "pyradiosky_file":
        return load_pyradiosky_file(path, precision=DOUBLE, **kwargs)
    return load_skyh5_multifile(filenames=[path], precision=DOUBLE, **kwargs)


@pytest.mark.parametrize("loader", ["pyradiosky_file", "skyh5_multifile"])
def test_planck_request_holds_stokes_i_as_planck_temperature(
    tmp_path: Path, loader: str
) -> None:
    stokes = _law_cube()
    freqs = _FREQS if loader == "pyradiosky_file" else _FREQS[1:2]
    if loader == "skyh5_multifile":
        stokes = stokes[:, 1:2]
    path = _write_foreign(tmp_path / "f.skyh5", stokes, freqs)
    sky = _load(path, loader, brightness_conversion="planck")
    healpix = sky.healpix
    assert healpix is not None and healpix.q_maps is not None
    assert sky.brightness_conversion == BrightnessConversion.PLANCK
    expected = np.array(
        [
            [_planck_from_rj(t, nu) for t in row]
            for row, nu in zip(stokes[0], freqs, strict=True)
        ]
    )
    _assert_ulps(healpix.maps, expected, 4)
    # The stored numbers are not reinterpreted: Q/U/V stay as stored.
    np.testing.assert_array_equal(healpix.q_maps, stokes[1])
    np.testing.assert_array_equal(healpix.u_maps, stokes[2])  # type: ignore[arg-type]
    np.testing.assert_array_equal(healpix.v_maps, stokes[3])  # type: ignore[arg-type]


@pytest.mark.parametrize("loader", ["pyradiosky_file", "skyh5_multifile"])
def test_planck_request_refuses_a_non_positive_temperature(
    tmp_path: Path, loader: str
) -> None:
    stokes = np.ones((4, 1, 48))
    stokes[0, 0, 5] = 0.0
    path = _write_foreign(tmp_path / "f.skyh5", stokes, np.array([150e6]))
    with pytest.raises(ValueError, match="T > 0 K"):
        _load(path, loader, brightness_conversion="planck")


def test_planck_map_is_saved_as_rayleigh_jeans_of_the_same_intensity(
    tmp_path: Path,
) -> None:
    npix = 48
    t_planck = np.outer(np.array([0.02, 30.0]), 1.0 + np.arange(npix) / npix)
    freqs = np.array([150e6, 100e6])
    sky = SkyModel(
        healpix=HealpixData(
            maps=t_planck,
            frequencies=freqs,
            nside=2,
            i_brightness_conversion="planck",
        ),
        precision=DOUBLE,
        brightness_conversion=BrightnessConversion.PLANCK,
    )
    path = str(tmp_path / "planck.skyh5")
    save_skyh5(sky, path)
    stored = _stored_stokes(path)  # channels ascending: 100, 150 MHz
    expected = np.array(
        [
            [_rj_from_planck(t, nu) for t in t_planck[k]]
            for k, nu in ((1, 100e6), (0, 150e6))
        ]
    )
    _assert_ulps(stored[0], expected, 4)
    assert _record(path)["brightness_conversion"] == "planck"
    # A Rayleigh-Jeans reader (pyradiosky) and RadioSim agree on the intensity.
    back = load_skyh5(path, precision=DOUBLE)
    assert back.brightness_conversion == BrightnessConversion.PLANCK
    assert back.healpix is not None
    _assert_ulps(back.healpix.maps, t_planck[::-1], 8)


def test_native_planck_hold_saves_and_round_trips(tmp_path: Path) -> None:
    """A Planck-held native map saves as Rayleigh-Jeans and comes back Planck.

    The native file stores the Rayleigh-Jeans temperature of the same
    intensity under a fresh native identity; ``load_skyh5`` restores the
    label, converts back and binds the identity to the Planck words. Q, U and
    V are Rayleigh-Jeans throughout and round-trip bit for bit.
    """
    source = str(tmp_path / "native.skyh5")
    save_skyh5(_native_model([150e6, 100e6]), source)
    rj = load_skyh5(source, precision=DOUBLE).healpix
    assert rj is not None
    held = load_pyradiosky_file(
        source, precision=DOUBLE, brightness_conversion="planck"
    )
    h = held.healpix
    assert h is not None and h.polarization_materialization is not None
    expected = np.array(
        [
            [_planck_from_rj(t, nu) for t in rj.maps[k]]
            for k, nu in enumerate(rj.frequencies)
        ]
    )
    _assert_ulps(h.maps, expected, 4)

    path = str(tmp_path / "again.skyh5")
    save_skyh5(held, path)
    with h5py.File(path, "r") as handle:
        assert NATIVE in handle.attrs
    assert _record(path)["brightness_conversion"] == "planck"
    _assert_ulps(_stored_stokes(path), _stored_stokes(source), 2)

    back = load_skyh5(path, precision=DOUBLE)
    b = back.healpix
    assert back.brightness_conversion == BrightnessConversion.PLANCK
    assert b is not None and b.polarization_materialization is not None
    assert b.tangent_polarization_frame == TangentPolarizationFrame.canonical("icrs")
    np.testing.assert_array_equal(b.frequencies, h.frequencies)
    _assert_ulps(b.maps, h.maps, 4)
    for name in ("q_maps", "u_maps", "v_maps"):
        np.testing.assert_array_equal(getattr(b, name), getattr(h, name))


@pytest.mark.parametrize("option", ["frequencies", "single", "skyh5_multifile"])
def test_native_loader_results_save_and_reload_exactly(
    tmp_path: Path, option: str
) -> None:
    """Every native result a YAML loader returns can be saved again.

    The identity-bearing payload gets explicit pixel IDs before it is bound,
    and a float32 payload is widened (exactly) to the native file's float64.
    """
    source = str(tmp_path / "native.skyh5")
    save_skyh5(_native_model([150e6, 100e6]), source)
    if option == "frequencies":
        loaded = load_pyradiosky_file(
            source, precision=DOUBLE, frequencies=np.array([100e6, 150e6])
        )
    elif option == "single":
        loaded = load_pyradiosky_file(source, precision=PrecisionConfig.single())
    else:
        paths = []
        for index, freq in enumerate((150e6, 100e6)):
            paths.append(str(tmp_path / f"chan{index}.skyh5"))
            save_skyh5(_native_model([freq]), paths[-1])
        loaded = load_skyh5_multifile(filenames=paths, precision=DOUBLE)
    got = loaded.healpix
    assert got is not None and got.polarization_materialization is not None
    path = str(tmp_path / "again.skyh5")
    save_skyh5(loaded, path)
    back = load_skyh5(path, precision=DOUBLE).healpix
    assert back is not None and back.polarization_materialization is not None
    np.testing.assert_array_equal(back.frequencies, got.frequencies)
    for name in ("maps", "q_maps", "u_maps", "v_maps"):
        np.testing.assert_array_equal(
            getattr(back, name), np.asarray(getattr(got, name), dtype=np.float64)
        )


def test_load_skyh5_refuses_a_label_other_than_the_recorded_one(
    tmp_path: Path,
) -> None:
    path = _write_foreign(tmp_path / "f.skyh5", np.ones((4, 1, 48)), np.array([150e6]))
    saved = str(tmp_path / "saved.skyh5")
    save_skyh5(load_pyradiosky_file(path, precision=DOUBLE), saved)
    with pytest.raises(ValueError, match="records the Stokes-I label"):
        load_skyh5(saved, precision=DOUBLE, brightness_conversion="planck")


@pytest.mark.parametrize("loader", ["pyradiosky_file", "skyh5_multifile"])
@pytest.mark.parametrize(
    ("rows", "has_qu", "has_v"),
    [
        ("I", False, False),
        ("IV", False, True),
        ("IQU", True, False),
        ("IQUV", True, True),
    ],
)
def test_exactly_zero_polarization_rows_are_dropped(
    tmp_path: Path, loader: str, rows: str, has_qu: bool, has_v: bool
) -> None:
    stokes = np.zeros((4, 1, 48))
    stokes[0] = 2.0
    if "Q" in rows:
        stokes[1] = 0.1
    if "V" in rows:
        stokes[3] = -0.2
    path = _write_foreign(tmp_path / "f.skyh5", stokes, np.array([150e6]))
    healpix = _load(path, loader).healpix
    assert healpix is not None
    assert (healpix.q_maps is not None) == has_qu
    assert (healpix.u_maps is not None) == has_qu
    assert (healpix.v_maps is not None) == has_v


@pytest.mark.parametrize("loader", ["pyradiosky_file", "skyh5_multifile"])
def test_thermodynamic_file_law_reads_stokes_i_as_planck(
    tmp_path: Path, loader: str
) -> None:
    stokes = _law_cube()[:, 1:2]
    path = _write_foreign(tmp_path / "f.skyh5", stokes, np.array([150e6]))
    sky = _load(path, loader, file_temperature_law="thermodynamic")
    healpix = sky.healpix
    assert healpix is not None
    assert sky.brightness_conversion == BrightnessConversion.RAYLEIGH_JEANS
    expected = np.array([[_rj_from_planck(t, 150e6) for t in stokes[0, 0]]])
    _assert_ulps(healpix.maps, expected, 4)
    np.testing.assert_array_equal(healpix.q_maps, stokes[1])  # type: ignore[arg-type]
    held = _load(
        path,
        loader,
        file_temperature_law="thermodynamic",
        brightness_conversion="planck",
    )
    assert held.healpix is not None
    np.testing.assert_array_equal(held.healpix.maps, stokes[0])


@pytest.mark.parametrize("loader", ["pyradiosky_file", "skyh5_multifile"])
def test_k_cmb_file_law_scales_all_four_stokes(tmp_path: Path, loader: str) -> None:
    stokes = _law_cube()[:, 1:2]
    path = _write_foreign(tmp_path / "f.skyh5", stokes, np.array([150e6]))
    t0 = 2.7255
    sky = _load(path, loader, file_temperature_law="k_cmb", cmb_temperature_k=t0)
    healpix = sky.healpix
    assert healpix is not None
    # Exact factor x^2 e^x / (e^x - 1)^2 in 50-digit arithmetic, and the same
    # conversion through astropy's equivalencies as a second, rounded oracle.
    x = _H * mpmath.mpf(150e6) / (_K * mpmath.mpf(t0))
    exact = x**2 * mpmath.exp(x) / mpmath.expm1(x) ** 2
    nu = 150e6 * u.Hz
    per_kcmb = (
        (1.0 * u.K)
        .to(u.MJy / u.sr, equivalencies=u.thermodynamic_temperature(nu, t0 * u.K))
        .to(u.K, equivalencies=u.brightness_temperature(nu))
        .value
    )
    assert abs(per_kcmb / float(exact) - 1) < 1e-15
    for got, row in zip(
        (healpix.maps, healpix.q_maps, healpix.u_maps, healpix.v_maps),
        stokes,
        strict=True,
    ):
        assert got is not None
        expected = np.array([[float(mpmath.mpf(value) * exact) for value in row[0]]])
        _assert_ulps(got, expected, 2)


def test_k_cmb_requires_a_cmb_temperature_and_other_laws_refuse_one(
    tmp_path: Path,
) -> None:
    path = _write_foreign(tmp_path / "f.skyh5", np.ones((4, 1, 48)), np.array([150e6]))
    with pytest.raises(ValueError, match="requires cmb_temperature_k"):
        load_pyradiosky_file(path, precision=DOUBLE, file_temperature_law="k_cmb")
    with pytest.raises(ValueError, match="only with file_temperature_law='k_cmb'"):
        load_skyh5_multifile(filenames=[path], precision=DOUBLE, cmb_temperature_k=2.7)
    for config_cls in (PyradioskyFileSourceConfig, Skyh5MultifileSourceConfig):
        field = (
            {"filename": "x.skyh5"}
            if config_cls is PyradioskyFileSourceConfig
            else {"filenames": ["x.skyh5"]}
        )
        with pytest.raises(ValueError, match="requires cmb_temperature_k"):
            config_cls(**field, file_temperature_law="k_cmb")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="only with file_temperature_law: k_cmb"):
            config_cls(**field, cmb_temperature_k=2.7)  # type: ignore[arg-type]
        config = config_cls(  # type: ignore[arg-type]
            **field, file_temperature_law="k_cmb", cmb_temperature_k=2.7255
        )
        kwargs = config.to_loader_request()[1]
        assert kwargs["file_temperature_law"] == "k_cmb"
        assert kwargs["cmb_temperature_k"] == 2.7255


@pytest.mark.parametrize("law", ["thermodynamic", "k_cmb"])
def test_a_file_law_is_refused_where_it_would_double_convert(
    tmp_path: Path, law: str
) -> None:
    extra: dict[str, Any] = {"file_temperature_law": law}
    if law == "k_cmb":
        extra["cmb_temperature_k"] = 2.7255
    path = _write_foreign(tmp_path / "f.skyh5", np.ones((4, 1, 48)), np.array([150e6]))
    saved = str(tmp_path / "radiosim.skyh5")
    save_skyh5(load_pyradiosky_file(path, precision=DOUBLE), saved)
    for loader in ("pyradiosky_file", "skyh5_multifile"):
        with pytest.raises(ValueError, match="convert them a second time"):
            _load(saved, loader, **extra)
    jy = _write_foreign(
        tmp_path / "jy.skyh5", np.ones((4, 1, 48)), np.array([150e6]), unit=u.Jy / u.sr
    )
    with pytest.raises(ValueError, match="has no temperature law"):
        _load(jy, "pyradiosky_file", **extra)
    native = str(tmp_path / "native.skyh5")
    save_skyh5(_native_model([150e6]), native)
    with h5py.File(native, "a") as handle:
        del handle.attrs[ATTRIBUTE]
    with pytest.raises(ValueError, match="convert them a second time"):
        _load(native, "pyradiosky_file", **extra)


def test_global_planck_does_not_reinterpret_a_rayleigh_jeans_file(
    tmp_path: Path,
) -> None:
    """A global ``planck`` keeps the intensity the file's RJ kelvin hold."""
    stokes = _law_cube()[:, 1:2]
    path = _write_foreign(tmp_path / "f.skyh5", stokes, np.array([150e6]))
    copy = str(tmp_path / "copy.skyh5")
    shutil.copy(path, copy)
    held = load_pyradiosky_file(copy, precision=DOUBLE, brightness_conversion="planck")
    assert held.healpix is not None
    back = np.array([_rj_from_planck(t, 150e6) for t in held.healpix.maps[0]])
    _assert_ulps(back, stokes[0, 0], 8)
