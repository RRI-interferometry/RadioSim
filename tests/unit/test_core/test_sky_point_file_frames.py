"""Coordinate frames of pyradiosky point-source files.

A pyradiosky point file stores its components in its own astropy frame. The
``pyradiosky_file`` and ``skyh5_multifile`` loaders used to read the file
frame's longitude and latitude as ICRS right ascension and declination, and to
keep Q/U in the file frame's North/East basis: an FK4 or FK5-B1950 file was
mispositioned by about 2300 arcsec, an FK5-J2000 file by 0.03 arcsec, and a
Galactic file failed with a raw ``AttributeError``.

Every expected value here is computed with astropy directly, independently of
the loader, from the coordinates the file stores: positions by
``SkyCoord.transform_to``, and the Q/U basis rotation for the rigid frames from
the rotation matrix astropy applies (cross-checked by the position angle
towards the file frame's transformed pole), or for FK4, whose E-terms make the
map non-rigid, by Richardson-extrapolated finite differences of astropy's
transform.
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import (
    CIRS,
    FK4,
    FK5,
    ICRS,
    AltAz,
    BarycentricMeanEcliptic,
    BarycentricTrueEcliptic,
    CustomBarycentricEcliptic,
    EarthLocation,
    FK4NoETerms,
    Galactic,
    SkyCoord,
    Supergalactic,
    UnitSphericalRepresentation,
)
from astropy.time import Time

from radiosim.core.precision import PrecisionConfig
from radiosim.core.sky.io.serialization import load_skyh5
from radiosim.core.sky.loaders.pyradiosky import load_pyradiosky_file
from radiosim.core.sky.loaders.skyh5_multifile import load_skyh5_multifile
from radiosim.core.sky.operations.region import SkyRegion

pyradiosky = pytest.importorskip("pyradiosky")
h5py = pytest.importorskip("h5py")

PRECISE = PrecisionConfig.extended()
FREQS_HZ = np.array([100e6, 150e6])

#: ICRS truth: ordinary directions, both sides of RA 0, and both poles.
TRUTH = SkyCoord(
    ra=[10.0, 200.0, 359.9995, 0.0004, 123.0, 271.0, 45.0, 300.0],
    dec=[30.0, -45.0, -70.0, 12.0, 89.95, -89.9, 0.0, 60.0],
    unit="deg",
    frame="icrs",
)
N_SRC = len(TRUTH)
STOKES_I = np.array([1.0, 2.0, 1.5, 0.7, 3.0, 0.4, 2.5, 1.2])
STOKES_Q = np.array([0.1, 0.0, -0.2, 0.05, 0.3, 0.02, -0.1, 0.07])
STOKES_U = np.array([0.0, 0.2, 0.1, -0.03, 0.1, -0.04, 0.15, 0.0])
STOKES_V = np.array([0.01, 0.0, 0.0, 0.02, 0.0, -0.01, 0.03, 0.0])
POL_AMPLITUDE = np.hypot(STOKES_Q, STOKES_U)

RIGID_FRAMES = {
    "fk5_j2000": FK5(equinox="J2000"),
    "fk5_b1950": FK5(equinox="B1950"),
    "fk5_j1975": FK5(equinox="J1975"),
    "galactic": Galactic(),
    "supergalactic": Supergalactic(),
    "fk4noeterms_b1950": FK4NoETerms(),
    "barycentric_mean_ecliptic": BarycentricMeanEcliptic(),
    "barycentric_true_ecliptic_j1980": BarycentricTrueEcliptic(equinox="J1980"),
    "custom_barycentric_ecliptic": CustomBarycentricEcliptic(obliquity=23.4 * u.deg),
}
FK4_FRAMES = {
    "fk4_b1950": FK4(),
    "fk4_obstime_j1990": FK4(obstime=Time("J1990")),
}
FRAMES = {**RIGID_FRAMES, **FK4_FRAMES}
LOADERS = ("pyradiosky_file", "skyh5_multifile")


# --------------------------------------------------------------------------- #
# Independent oracles
# --------------------------------------------------------------------------- #


def _icrs_north_east(ra_rad: np.ndarray, dec_rad: np.ndarray):
    north = np.stack(
        (
            -np.sin(dec_rad) * np.cos(ra_rad),
            -np.sin(dec_rad) * np.sin(ra_rad),
            np.cos(dec_rad),
        ),
        axis=-1,
    )
    east = np.stack((-np.sin(ra_rad), np.cos(ra_rad), np.zeros_like(ra_rad)), -1)
    return north, east


def _pole_angle(file_coords: SkyCoord) -> np.ndarray:
    """File North's ICRS position angle: the great circle to the file pole.

    Exact for a rigid rotation, which maps great circles to great circles.
    """
    icrs = file_coords.transform_to(ICRS())
    pole = SkyCoord(0.0, 90.0, unit="deg", frame=file_coords.frame).transform_to(ICRS())
    return np.asarray(icrs.position_angle(pole).rad, dtype=np.float64)


def _finite_difference_angle(file_coords: SkyCoord) -> np.ndarray:
    """File North's ICRS position angle by differencing astropy's transform.

    Central differences along file North at three steps, Richardson
    extrapolated twice, so the truncation error is O(h^6); the floor is set
    by float64 cancellation, a few 1e-12 rad.
    """
    icrs = file_coords.transform_to(ICRS())
    north, east = _icrs_north_east(icrs.ra.rad, icrs.dec.rad)
    derivatives = []
    for step in (2.0**-10, 2.0**-11, 2.0**-12):
        plus = file_coords.directional_offset_by(0 * u.rad, step * u.rad)
        minus = file_coords.directional_offset_by(0 * u.rad, -step * u.rad)
        derivatives.append(
            (
                plus.transform_to(ICRS()).cartesian.xyz.value.T
                - minus.transform_to(ICRS()).cartesian.xyz.value.T
            )
            / (2 * np.sin(step))
        )
    first = (4 * derivatives[1] - derivatives[0]) / 3
    second = (4 * derivatives[2] - derivatives[1]) / 3
    derivative = (16 * second - first) / 15
    return np.arctan2(
        np.sum(derivative * east, axis=-1), np.sum(derivative * north, axis=-1)
    )


def _matrix_angle(file_coords: SkyCoord) -> np.ndarray:
    """File North's ICRS position angle through astropy's rotation matrix.

    The columns of ``R`` are the ICRS images of the file frame's x, y and z
    axes, each transformed by astropy as a direction; a rigid frame maps the
    tangent vector North to ``R @ North``.
    """
    frame = file_coords.frame.replicate_without_data()
    axes = ((0.0, 0.0), (90.0, 0.0), (0.0, 90.0))
    rotation = np.stack(
        [
            SkyCoord(lon, lat, unit="deg", frame=frame)
            .transform_to(ICRS())
            .cartesian.xyz.value
            for lon, lat in axes
        ],
        axis=-1,
    )
    spherical = file_coords.frame.represent_as(UnitSphericalRepresentation)
    lon, lat = spherical.lon.rad, spherical.lat.rad
    file_north = np.stack(
        (-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), -1
    )
    pushed = file_north @ rotation.T
    icrs = file_coords.transform_to(ICRS())
    north, east = _icrs_north_east(icrs.ra.rad, icrs.dec.rad)
    return np.arctan2(np.sum(pushed * east, -1), np.sum(pushed * north, -1))


def _oracle_angle(name: str, file_coords: SkyCoord) -> tuple[np.ndarray, float]:
    """Return (angle, tolerance on |delta(Q + iU)| / |P|) for one frame.

    Measured worst cases: 7e-16 against the matrix oracle, 1e-12 against the
    finite-difference oracle (its own floor).
    """
    if name in RIGID_FRAMES:
        return _matrix_angle(file_coords), 4e-15
    return _finite_difference_angle(file_coords), 1e-11


def _stored_coords(path: Path) -> SkyCoord:
    """The coordinates a skyh5 file stores, as pyradiosky reads them."""
    return pyradiosky.SkyModel.from_skyh5(str(path)).skycoord


def _rotated(q: np.ndarray, u_: np.ndarray, angle: np.ndarray) -> np.ndarray:
    return (q + 1j * u_) * np.exp(2j * angle)


# --------------------------------------------------------------------------- #
# File writers
# --------------------------------------------------------------------------- #


def _file_coords(frame) -> SkyCoord:
    """The truth expressed in ``frame``, as the file will store it."""
    return TRUTH.transform_to(frame)


def _stokes(q: np.ndarray, u_: np.ndarray, n_freq: int) -> np.ndarray:
    """Stokes cube ``(4, n_freq, N)``; channel ``k`` is scaled by ``k + 1``."""
    rows = np.stack([STOKES_I, q, u_, STOKES_V])
    return np.stack([rows * (k + 1) for k in range(n_freq)], axis=1)


def _write_point(
    path: Path,
    coords: SkyCoord,
    stokes: np.ndarray,
    *,
    spectral_type: str,
    freqs_hz: np.ndarray | None = None,
) -> None:
    kwargs = {}
    if spectral_type == "full":
        kwargs["freq_array"] = np.asarray(freqs_hz) * u.Hz
    elif spectral_type == "spectral_index":
        kwargs["spectral_index"] = np.full(coords.shape[0], -0.7)
        kwargs["reference_frequency"] = np.full(coords.shape[0], 100e6) * u.Hz
    pyradiosky.SkyModel(
        name=[f"src{i}" for i in range(coords.shape[0])],
        skycoord=coords,
        stokes=stokes * u.Jy,
        spectral_type=spectral_type,
        component_type="point",
        **kwargs,
    ).write_skyh5(str(path), clobber=True)


def _load(
    loader: str,
    tmp_path: Path,
    coords: SkyCoord,
    q: np.ndarray,
    u_: np.ndarray,
    *,
    region: SkyRegion | None = None,
    tag: str = "sky",
):
    """Write ``coords`` with file-basis ``q``/``u_`` and load it with ``loader``.

    ``pyradiosky_file`` reads one ``spectral_index`` file; ``skyh5_multifile``
    reads two single-channel ``full`` files. Returns the loaded sky and the
    coordinates the (first) file stores.
    """
    if loader == "pyradiosky_file":
        path = tmp_path / f"{tag}.skyh5"
        _write_point(path, coords, _stokes(q, u_, 1), spectral_type="spectral_index")
        sky = load_pyradiosky_file(str(path), precision=PRECISE, region=region)
        return sky, _stored_coords(path)
    paths = []
    for k, freq in enumerate(FREQS_HZ):
        path = tmp_path / f"{tag}_{k}.skyh5"
        stokes = _stokes(q, u_, k + 1)[:, k : k + 1, :]
        _write_point(
            path, coords, stokes, spectral_type="full", freqs_hz=np.array([freq])
        )
        paths.append(str(path))
    sky = load_skyh5_multifile(filenames=paths, precision=PRECISE, region=region)
    return sky, _stored_coords(Path(paths[0]))


def _unit_vectors(ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            np.cos(dec_rad) * np.cos(ra_rad),
            np.cos(dec_rad) * np.sin(ra_rad),
            np.sin(dec_rad),
        ),
        axis=-1,
    )


# --------------------------------------------------------------------------- #
# Positions
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("frame_name", sorted(FRAMES))
def test_positions_equal_a_direct_astropy_transform(tmp_path, loader, frame_name):
    sky, stored = _load(
        loader, tmp_path, _file_coords(FRAMES[frame_name]), STOKES_Q * 0, STOKES_U * 0
    )

    expected = stored.transform_to(ICRS())
    got = _unit_vectors(sky.point.ra_rad, sky.point.dec_rad)
    want = _unit_vectors(expected.ra.rad, expected.dec.rad)
    # Float64 rounding of the same astropy transform: a few 1e-16.
    assert np.max(np.linalg.norm(got - want, axis=-1)) < 1e-15
    assert np.all((sky.point.ra_rad >= 0) & (sky.point.ra_rad < 2 * np.pi))
    # Within the float64 round-trip floor of the ICRS truth as well, except
    # that astropy's own FK4 round trip at an obstime other than the equinox
    # is not exact (it inverts its non-orthogonal B matrix by transposing):
    # 4.5e-13 at J1990.
    truth = _unit_vectors(TRUTH.ra.rad, TRUTH.dec.rad)
    round_trip = 1e-12 if frame_name == "fk4_obstime_j1990" else 1e-14
    assert np.max(np.linalg.norm(got - truth, axis=-1)) < round_trip
    # The sources straddling RA 0 stay on their own side of it.
    assert sky.point.ra_rad[2] > np.pi > sky.point.ra_rad[3]


# --------------------------------------------------------------------------- #
# Linear polarization
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("frame_name", sorted(FRAMES))
def test_q_u_rotate_by_twice_the_position_angle_offset(tmp_path, loader, frame_name):
    sky, stored = _load(
        loader, tmp_path, _file_coords(FRAMES[frame_name]), STOKES_Q, STOKES_U
    )
    angle, tolerance = _oracle_angle(frame_name, stored)

    got = sky.point.stokes_q + 1j * sky.point.stokes_u
    residual = np.abs(got - _rotated(STOKES_Q, STOKES_U, angle)) / POL_AMPLITUDE.max()
    assert residual.max() < tolerance
    if frame_name in RIGID_FRAMES:
        # Second oracle, away from the poles where position_angle towards a
        # nearby pole is ill-conditioned (it is exact for a rigid rotation).
        ordinary = np.abs(TRUTH.dec.deg) < 80.0
        pole = _rotated(STOKES_Q, STOKES_U, _pole_angle(stored))
        assert np.max(np.abs(got - pole)[ordinary]) / POL_AMPLITUDE.max() < 4e-15
    # Controls: the opposite rotation and no rotation (the old behaviour) are
    # both far outside the tolerance.
    wrong_sign = np.abs(got - _rotated(STOKES_Q, STOKES_U, -angle))
    assert wrong_sign.max() / POL_AMPLITUDE.max() > 1e3 * tolerance
    unrotated = np.abs(got - (STOKES_Q + 1j * STOKES_U))
    assert unrotated.max() / POL_AMPLITUDE.max() > 1e3 * tolerance
    # The basis rotation preserves |P|, I and V exactly as stored.
    np.testing.assert_allclose(np.abs(got), POL_AMPLITUDE, rtol=1e-15, atol=1e-17)
    np.testing.assert_array_equal(sky.point.flux, STOKES_I)
    np.testing.assert_array_equal(sky.point.stokes_v, STOKES_V)

    if loader == "skyh5_multifile":
        spectrum = sky.point.spectrum
        for k in range(FREQS_HZ.size):
            channel = spectrum.stokes_q[k] + 1j * spectrum.stokes_u[k]
            expected = (k + 1) * _rotated(STOKES_Q, STOKES_U, angle)
            assert np.max(np.abs(channel - expected)) / POL_AMPLITUDE.max() < (
                (k + 1) * tolerance
            )
            np.testing.assert_array_equal(spectrum.flux[k], (k + 1) * STOKES_I)
            np.testing.assert_array_equal(spectrum.stokes_v[k], (k + 1) * STOKES_V)


def _fk4_angle_at_40_digits(file_coords: SkyCoord, *, e_terms_scale: int):
    """FK4 North's ICRS position angle from a 40-digit derivative of the map.

    A unit FK4 direction ``v`` goes to ``M normalize(v - e + (e.v) v)``: the
    E-terms of aberration ``e`` are removed, then the FK4NoETerms-to-ICRS matrix
    ``M`` is applied. The derivative along North is taken numerically at 40
    digits, so nothing of the loader's closed form enters. ``e_terms_scale`` 0
    drops the E-terms (the control).
    """
    mpmath = pytest.importorskip("mpmath")
    from astropy.coordinates.builtin_frames.fk4 import fk4_e_terms

    frame = file_coords.frame
    no_e_terms = FK4NoETerms(equinox=frame.equinox, obstime=frame.obstime)
    columns = [
        SkyCoord(lon, lat, unit="deg", frame=no_e_terms)
        .transform_to(ICRS())
        .cartesian.xyz.value
        for lon, lat in ((0.0, 0.0), (90.0, 0.0), (0.0, 90.0))
    ]
    angles = []
    with mpmath.workdps(40):
        matrix = mpmath.matrix(np.stack(columns, axis=-1).tolist())
        e = [e_terms_scale * mpmath.mpf(float(x)) for x in fk4_e_terms(frame.equinox)]
        for lon_value, lat_value in zip(
            file_coords.ra.rad, file_coords.dec.rad, strict=True
        ):
            lon, lat = mpmath.mpf(float(lon_value)), mpmath.mpf(float(lat_value))

            def image(t, lon=lon, lat=lat):
                # Moving North by t is adding t to the latitude.
                v = [
                    mpmath.cos(lat + t) * mpmath.cos(lon),
                    mpmath.cos(lat + t) * mpmath.sin(lon),
                    mpmath.sin(lat + t),
                ]
                along = sum(a * b for a, b in zip(e, v, strict=True))
                moved = mpmath.matrix(
                    [a - b + along * a for a, b in zip(v, e, strict=True)]
                )
                return matrix * (moved / mpmath.norm(moved))

            position = image(mpmath.mpf(0))
            derivative = [mpmath.diff(lambda t, k=k: image(t)[k], 0) for k in range(3)]
            ra = mpmath.atan2(position[1], position[0])
            dec = mpmath.atan2(position[2], mpmath.hypot(position[0], position[1]))
            north = [
                -mpmath.sin(dec) * mpmath.cos(ra),
                -mpmath.sin(dec) * mpmath.sin(ra),
                mpmath.cos(dec),
            ]
            east = [-mpmath.sin(ra), mpmath.cos(ra), mpmath.mpf(0)]
            angles.append(
                float(
                    mpmath.atan2(
                        sum(a * b for a, b in zip(derivative, east, strict=True)),
                        sum(a * b for a, b in zip(derivative, north, strict=True)),
                    )
                )
            )
    return np.array(angles)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("frame_name", sorted(FK4_FRAMES))
def test_fk4_e_terms_are_differentiated_exactly(tmp_path, loader, frame_name):
    sky, stored = _load(
        loader, tmp_path, _file_coords(FRAMES[frame_name]), STOKES_Q, STOKES_U
    )
    got = sky.point.stokes_q + 1j * sky.point.stokes_u

    exact = _rotated(
        STOKES_Q, STOKES_U, _fk4_angle_at_40_digits(stored, e_terms_scale=1)
    )
    # A float64 rounding of a position turns North there by 1/cos(dec) as much,
    # and two of the sources are within 0.1 deg of a pole.
    residual = np.abs(got - exact) / POL_AMPLITUDE.max()
    assert np.max(residual * np.cos(sky.point.dec_rad)) < 4e-15
    # Control: the rotation without the E-terms is far outside the bound.
    rigid = _rotated(
        STOKES_Q, STOKES_U, _fk4_angle_at_40_digits(stored, e_terms_scale=0)
    )
    assert np.max(np.abs(got - rigid)) / POL_AMPLITUDE.max() > 1e-6


@pytest.mark.parametrize("frame_name", ["fk5_b1950", "fk4_b1950", "galactic"])
def test_full_spectrum_channels_rotate_with_the_reference_row(tmp_path, frame_name):
    freqs = np.array([100e6, 120e6, 140e6])
    path = tmp_path / "full.skyh5"
    _write_point(
        path,
        _file_coords(FRAMES[frame_name]),
        _stokes(STOKES_Q, STOKES_U, freqs.size),
        spectral_type="full",
        freqs_hz=freqs,
    )
    sky = load_pyradiosky_file(
        str(path), precision=PRECISE, reference_frequency_hz=120e6
    )
    angle, tolerance = _oracle_angle(frame_name, _stored_coords(path))

    reference = sky.point.stokes_q + 1j * sky.point.stokes_u
    expected_reference = 2 * _rotated(STOKES_Q, STOKES_U, angle)
    assert np.max(np.abs(reference - expected_reference)) / POL_AMPLITUDE.max() < (
        2 * tolerance
    )
    spectrum = sky.point.spectrum
    for k in range(freqs.size):
        channel = spectrum.stokes_q[k] + 1j * spectrum.stokes_u[k]
        expected = (k + 1) * _rotated(STOKES_Q, STOKES_U, angle)
        assert np.max(np.abs(channel - expected)) / POL_AMPLITUDE.max() < (
            (k + 1) * tolerance
        )
        np.testing.assert_array_equal(spectrum.flux[k], (k + 1) * STOKES_I)
        np.testing.assert_array_equal(spectrum.stokes_v[k], (k + 1) * STOKES_V)


def test_source_exactly_at_the_file_pole_uses_the_limit_basis(tmp_path):
    """At a file pole, file North is the limit along the stored longitude.

    Approaching the pole along the meridian ``lon``, North points along the
    meridian ``lon + 180 deg`` beyond it. A rigid rotation maps that great
    circle to a great circle, so its position angle at the pole's ICRS image,
    towards the image of any point on it, is the exact oracle.
    """
    frame = FK5(equinox="B1950")
    lon = np.array([37.0, 37.0])
    lat = np.array([90.0, 89.99])
    coords = SkyCoord(lon, lat, unit="deg", frame=frame)
    q = np.array([0.3, 0.3])
    u_ = np.array([-0.1, -0.1])
    path = tmp_path / "pole.skyh5"
    stokes = np.stack([np.ones(2), q, u_, np.zeros(2)])[:, None, :]
    _write_point(path, coords, stokes, spectral_type="spectral_index")
    sky = load_pyradiosky_file(str(path), precision=PRECISE)
    got = sky.point.stokes_q + 1j * sky.point.stokes_u
    stored = _stored_coords(path)
    assert stored.frame.represent_as(UnitSphericalRepresentation).lat.deg[0] == 90.0

    pole_icrs = stored[0].transform_to(ICRS())
    beyond = SkyCoord(lon[0] + 180.0, 89.0, unit="deg", frame=frame).transform_to(
        ICRS()
    )
    pole_angle = pole_icrs.position_angle(beyond).rad
    expected_pole = (q[0] + 1j * u_[0]) * np.exp(2j * pole_angle)
    assert abs(got[0] - expected_pole) / abs(q[0] + 1j * u_[0]) < 1e-14
    expected_near = _rotated(q[1:], u_[1:], _matrix_angle(stored[1:]))[0]
    assert abs(got[1] - expected_near) / abs(q[1] + 1j * u_[1]) < 4e-15
    # The wrong sign at the pole is far off.
    wrong = (q[0] + 1j * u_[0]) * np.exp(-2j * pole_angle)
    assert abs(got[0] - wrong) > 1e-3


# --------------------------------------------------------------------------- #
# ICRS files are read exactly as stored
# --------------------------------------------------------------------------- #


def _assert_same_values(got: np.ndarray, want: np.ndarray, dtype: np.dtype) -> None:
    """Everything a byte comparison checks except padding bytes.

    The dtype, the shape, every value (a NaN never equals anything) and the sign
    of every zero. An x86-64 ``float128`` holds an 80-bit number in 16 bytes, so
    two equal values may differ in their six padding bytes.
    """
    got = np.asarray(got)
    assert got.dtype == dtype
    assert got.shape == np.shape(want)
    assert np.array_equal(got, want, equal_nan=False)
    assert np.array_equal(np.signbit(got), np.signbit(want))


@pytest.mark.parametrize("loader", LOADERS)
def test_icrs_file_loads_exactly_as_stored(tmp_path, loader):
    sky, stored = _load(loader, tmp_path, TRUTH, STOKES_Q, STOKES_U)

    # What the loaders returned before frames were honoured: the stored
    # longitude/latitude and Stokes values, unchanged.
    stored_ra = np.array(stored.ra.to_value(u.rad), dtype=np.float64)
    stored_dec = np.array(stored.dec.to_value(u.rad), dtype=np.float64)
    assert sky.point.ra_rad.tobytes() == stored_ra.tobytes()
    assert sky.point.dec_rad.tobytes() == stored_dec.tobytes()
    # ``PRECISE`` stores the Stokes columns as ``float128``, which on x86-64 is an
    # 80-bit number in 16 bytes: the stored float64 converts to it exactly, so the
    # values are compared, not the bytes (six of the sixteen are padding).
    flux_dtype = np.dtype(PRECISE.sky_model.get_dtype("flux"))
    _assert_same_values(sky.point.stokes_q, STOKES_Q, flux_dtype)
    _assert_same_values(sky.point.stokes_u, STOKES_U, flux_dtype)
    _assert_same_values(sky.point.flux, STOKES_I, flux_dtype)
    _assert_same_values(sky.point.stokes_v, STOKES_V, flux_dtype)


# --------------------------------------------------------------------------- #
# Region filters act on ICRS positions
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("loader", LOADERS)
def test_region_filter_selects_on_icrs_positions(tmp_path, loader):
    frame = FK5(equinox="B1950")
    # Source 0 sits at the region centre in ICRS; source 1 sits where source
    # 0's B1950 coordinates would land if they were read as ICRS.
    centre = SkyCoord(150.0, 20.0, unit="deg", frame="icrs")
    b1950 = centre.transform_to(frame)
    misread = SkyCoord(b1950.ra, b1950.dec, frame="icrs")
    assert centre.separation(misread).deg > 0.3
    truth = SkyCoord([centre.ra, misread.ra], [centre.dec, misread.dec], frame="icrs")
    coords = truth.transform_to(frame)
    region = SkyRegion.sky_circle(ra_deg=150.0, dec_deg=20.0, radius_deg=0.1)

    q = np.array([0.1, 0.2])
    u_ = np.array([0.05, -0.1])
    if loader == "pyradiosky_file":
        path = tmp_path / "region.skyh5"
        stokes = np.stack([np.array([1.0, 2.0]), q, u_, np.zeros(2)])[:, None, :]
        _write_point(path, coords, stokes, spectral_type="spectral_index")
        sky = load_pyradiosky_file(str(path), precision=PRECISE, region=region)
        stored = _stored_coords(path)
    else:
        paths = []
        for k, freq in enumerate(FREQS_HZ):
            path = tmp_path / f"region_{k}.skyh5"
            stokes = np.stack([np.array([1.0, 2.0]), q, u_, np.zeros(2)])
            _write_point(
                path,
                coords,
                (k + 1) * stokes[:, None, :],
                spectral_type="full",
                freqs_hz=np.array([freq]),
            )
            paths.append(str(path))
        sky = load_skyh5_multifile(filenames=paths, precision=PRECISE, region=region)
        stored = _stored_coords(Path(paths[0]))

    # Source 0 kept, source 1 (inside the region only if misread) dropped.
    assert sky.point.ra_rad.shape == (1,)
    expected = stored[0].transform_to(ICRS())
    assert abs(sky.point.ra_rad[0] - expected.ra.rad) < 1e-15
    assert abs(sky.point.dec_rad[0] - expected.dec.rad) < 1e-15
    np.testing.assert_array_equal(sky.point.flux, [1.0])
    angle = _matrix_angle(stored[:1])
    got = sky.point.stokes_q + 1j * sky.point.stokes_u
    assert abs(got[0] - _rotated(q[:1], u_[:1], angle)[0]) / abs(q[0] + 1j * u_[0]) < (
        4e-15
    )
    if loader == "skyh5_multifile":
        assert sky.point.spectrum.flux.shape == (2, 1)


# --------------------------------------------------------------------------- #
# Other routes into the same path
# --------------------------------------------------------------------------- #


def test_load_skyh5_routes_a_non_icrs_point_file_through_the_conversion(tmp_path):
    coords = _file_coords(FK4())
    path = tmp_path / "fk4.skyh5"
    _write_point(
        path, coords, _stokes(STOKES_Q, STOKES_U, 1), spectral_type="spectral_index"
    )
    sky = load_skyh5(str(path), precision=PRECISE)
    direct = load_pyradiosky_file(str(path), precision=PRECISE)
    assert sky.point.ra_rad.tobytes() == direct.point.ra_rad.tobytes()
    _assert_same_values(
        sky.point.stokes_u, direct.point.stokes_u, direct.point.stokes_u.dtype
    )
    expected = coords.transform_to(ICRS())
    got = _unit_vectors(sky.point.ra_rad, sky.point.dec_rad)
    want = _unit_vectors(expected.ra.rad, expected.dec.rad)
    assert np.max(np.linalg.norm(got - want, axis=-1)) < 1e-15


# --------------------------------------------------------------------------- #
# Frames without an exact basis rotation, and rejected frames
# --------------------------------------------------------------------------- #


def _cirs() -> CIRS:
    return CIRS(obstime=Time("2020-01-01T00:00:00", scale="utc"))


@pytest.mark.parametrize("loader", LOADERS)
def test_unpolarized_cirs_file_loads_at_astropy_positions(tmp_path, loader):
    sky, stored = _load(
        loader, tmp_path, _file_coords(_cirs()), STOKES_Q * 0, STOKES_U * 0
    )
    expected = stored.transform_to(ICRS())
    got = _unit_vectors(sky.point.ra_rad, sky.point.dec_rad)
    want = _unit_vectors(expected.ra.rad, expected.dec.rad)
    assert np.max(np.linalg.norm(got - want, axis=-1)) < 1e-15
    np.testing.assert_array_equal(sky.point.stokes_q, 0.0)
    np.testing.assert_array_equal(sky.point.stokes_v, STOKES_V)


@pytest.mark.parametrize("loader", LOADERS)
def test_polarized_cirs_file_is_rejected_naming_file_and_frame(tmp_path, loader):
    from radiosim.core.sky.support.point_frames import UnsupportedPointFrameError

    coords = _file_coords(_cirs())
    with pytest.raises(UnsupportedPointFrameError) as info:
        _load(loader, tmp_path, coords, STOKES_Q, STOKES_U)
    message = str(info.value)
    assert "cirs" in message
    assert "linearly polarized" in message
    assert str(tmp_path) in message
    assert isinstance(info.value, ValueError)


def test_multifile_names_the_polarized_channel_file(tmp_path):
    from radiosim.core.sky.support.point_frames import UnsupportedPointFrameError

    coords = _file_coords(_cirs())
    paths = []
    for k, freq in enumerate(FREQS_HZ):
        path = tmp_path / f"chan{k}.skyh5"
        q = STOKES_Q * k  # channel 0 unpolarized, channel 1 polarized
        stokes = np.stack([STOKES_I, q, STOKES_U * k, STOKES_V])[:, None, :]
        _write_point(
            path, coords, stokes, spectral_type="full", freqs_hz=np.array([freq])
        )
        paths.append(str(path))
    with pytest.raises(UnsupportedPointFrameError, match="chan1.skyh5"):
        load_skyh5_multifile(filenames=paths, precision=PRECISE)


def _strip(path: Path, key: str) -> None:
    with h5py.File(path, "a") as handle:
        del handle[f"Header/skycoord/{key}"]


@pytest.mark.parametrize("loader", LOADERS)
def test_time_dependent_frame_without_obstime_is_rejected(tmp_path, loader):
    from radiosim.core.sky.support.point_frames import UnsupportedPointFrameError

    coords = _file_coords(_cirs())
    paths = []
    for k, freq in enumerate(FREQS_HZ[: 1 if loader == "pyradiosky_file" else 2]):
        path = tmp_path / f"noepoch_{k}.skyh5"
        _write_point(
            path,
            coords,
            _stokes(STOKES_Q * 0, STOKES_U * 0, 1),
            spectral_type="full",
            freqs_hz=np.array([freq]),
        )
        _strip(path, "obstime")
        paths.append(str(path))
    with pytest.raises(UnsupportedPointFrameError, match="obstime") as info:
        if loader == "pyradiosky_file":
            load_pyradiosky_file(paths[0], precision=PRECISE)
        else:
            load_skyh5_multifile(filenames=paths, precision=PRECISE)
    assert "cirs" in str(info.value)
    assert "noepoch_0.skyh5" in str(info.value)


@pytest.mark.parametrize("loader", LOADERS)
def test_frame_astropy_cannot_transform_is_rejected(tmp_path, loader):
    from radiosim.core.sky.support.point_frames import UnsupportedPointFrameError

    location = EarthLocation(lat=-30 * u.deg, lon=21 * u.deg, height=1000 * u.m)
    frame = AltAz(obstime=Time("2020-01-01T00:00:00"), location=location)
    coords = SkyCoord(az=[10.0, 200.0] * u.deg, alt=[30.0, 60.0] * u.deg, frame=frame)
    stokes = np.stack([np.ones(2), np.zeros(2), np.zeros(2), np.zeros(2)])
    paths = []
    for k, freq in enumerate(FREQS_HZ[: 1 if loader == "pyradiosky_file" else 2]):
        path = tmp_path / f"altaz_{k}.skyh5"
        _write_point(
            path,
            coords,
            stokes[:, None, :],
            spectral_type="full",
            freqs_hz=np.array([freq]),
        )
        _strip(path, "location")
        paths.append(str(path))
    with pytest.raises(UnsupportedPointFrameError, match="cannot transform") as info:
        if loader == "pyradiosky_file":
            load_pyradiosky_file(paths[0], precision=PRECISE)
        else:
            load_skyh5_multifile(filenames=paths, precision=PRECISE)
    assert "altaz" in str(info.value)
    assert "altaz_0.skyh5" in str(info.value)
    assert info.value.__cause__ is not None


def test_multifile_rejects_files_in_different_frames(tmp_path):
    paths = []
    for k, (freq, frame) in enumerate(zip(FREQS_HZ, (FK5(), FK4()), strict=True)):
        path = tmp_path / f"mixed_{k}.skyh5"
        _write_point(
            path,
            _file_coords(frame),
            _stokes(STOKES_Q * 0, STOKES_U * 0, 1),
            spectral_type="full",
            freqs_hz=np.array([freq]),
        )
        paths.append(str(path))
    with pytest.raises(
        ValueError, match="mismatched point-source coordinate frame"
    ) as info:
        load_skyh5_multifile(filenames=paths, precision=PRECISE)
    # Both frames are given with their attributes.
    assert "mixed_0.skyh5='fk5 (equinox=J2000.000)'" in str(info.value)
    assert "mixed_1.skyh5='fk4 (equinox=B1950.000, obstime=B1950.000)'" in str(
        info.value
    )


def test_multifile_tells_two_equinoxes_of_one_frame_apart(tmp_path):
    paths = []
    frames = (FK5(equinox="J2000"), FK5(equinox="J1975"))
    for k, (freq, frame) in enumerate(zip(FREQS_HZ, frames, strict=True)):
        path = tmp_path / f"equinox_{k}.skyh5"
        _write_point(
            path,
            _file_coords(frame),
            _stokes(STOKES_Q * 0, STOKES_U * 0, 1),
            spectral_type="full",
            freqs_hz=np.array([freq]),
        )
        paths.append(str(path))
    with pytest.raises(ValueError, match="mismatched point-source") as info:
        load_skyh5_multifile(filenames=paths, precision=PRECISE)
    assert "equinox_0.skyh5='fk5 (equinox=J2000.000)'" in str(info.value)
    assert "equinox_1.skyh5='fk5 (equinox=J1975.000)'" in str(info.value)


# --------------------------------------------------------------------------- #
# End to end: the public config path through Simulator
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", LOADERS)
def test_b1950_and_icrs_files_give_the_same_visibilities(tmp_path, kind):
    from radiosim.api import Simulator
    from tests.fixtures.configs import valid_config_mapping, with_receptor_frame

    freqs = np.array([100e6, 101e6])
    # A few polarized sources near the zenith of the test array at the run
    # epoch, so the beam does not hide them.
    truth = SkyCoord(
        ra=[100.0, 104.0, 97.0, 101.5],
        dec=[-30.0, -27.0, -33.5, -31.0],
        unit="deg",
        frame="icrs",
    )
    stokes_rows = np.stack(
        [
            np.array([5.0, 3.0, 2.0, 4.0]),
            np.array([0.5, -0.3, 0.2, 0.0]),
            np.array([0.0, 0.4, -0.25, 0.6]),
            np.array([0.05, 0.0, -0.02, 0.0]),
        ]
    )
    results = {}
    for name, frame in (("icrs", ICRS()), ("b1950", FK5(equinox="B1950"))):
        coords = truth.transform_to(frame)
        if name == "b1950":
            # The file stores Q/U in its own basis: undo the ICRS rotation.
            angle = _pole_angle(coords)
            file_pol = (stokes_rows[1] + 1j * stokes_rows[2]) * np.exp(-2j * angle)
            stokes = stokes_rows.copy()
            stokes[1], stokes[2] = file_pol.real, file_pol.imag
        else:
            stokes = stokes_rows
        sky_dir = tmp_path / name
        sky_dir.mkdir()
        if kind == "pyradiosky_file":
            path = sky_dir / "sky.skyh5"
            _write_point(
                path,
                coords,
                np.stack([stokes, stokes], axis=1),
                spectral_type="full",
                freqs_hz=freqs,
            )
            source = {"kind": "pyradiosky_file", "filename": str(path)}
        else:
            filenames = []
            for k, freq in enumerate(freqs):
                path = sky_dir / f"sky_{k}.skyh5"
                _write_point(
                    path,
                    coords,
                    stokes[:, None, :],
                    spectral_type="full",
                    freqs_hz=np.array([freq]),
                )
                filenames.append(str(path))
            source = {"kind": "skyh5_multifile", "filenames": filenames}
        mapping = valid_config_mapping(
            tmp_path,
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": freqs.tolist(),
                "channel_widths_hz": [1e6, 1e6],
            },
            obs_time={
                "start_time": "2025-01-01T00:00:00",
                "duration_seconds": 1.0,
                "time_step_seconds": 1.0,
                "exposure_rule": "full_cadence",
            },
            sky_model={"sources": [source]},
        )
        results[name] = Simulator.from_mapping(
            with_receptor_frame(mapping), base_dir=tmp_path
        ).run(progress=False)

    reference = np.asarray(results["icrs"].visibilities)
    candidate = np.asarray(results["b1950"].visibilities)
    scale = np.max(np.abs(reference))
    assert scale > 0.0
    assert candidate.dtype == reference.dtype == np.complex128
    # The two loaded skies differ only by float64 rounding of the B1950 round
    # trip: 2.8e-16 rad in position, 2.1e-16 of |P| in Q/U. The solver's
    # finite-difference ICRS-to-AltAz Q/U transport turns that position
    # rounding into a ~1e-12 rad basis difference, so the measured residual
    # is 1.2e-13 here (4e-15 for the same sky unpolarized). Before the
    # frame was honoured it was 0.42.
    assert np.max(np.abs(candidate - reference)) / scale < 1e-12
