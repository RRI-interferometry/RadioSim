"""Local tangents of the ICRS to AltAz map against a 50-digit reference.

Oracle.  ``_ApparentMap`` evaluates the pressure-zero apparent-place formulae
(solar light deflection, aberration, then the bias-precession-nutation, Earth
rotation, polar motion and latitude rotations) in 50-digit arithmetic. The
astrometry parameters are the float64 ones ERFA forms for the site and time,
taken as exact. It differentiates by a central difference with a step of 1e-18,
whose truncation and rounding are both far below float64. It shares no code
with RadioSim, and ``test_reference_map_is_the_astropy_transform`` ties it to
the public Astropy transform.

At a pole the supplied longitude names the tangent basis. The reference takes
East and North from that longitude at every latitude.
"""

from __future__ import annotations

import pathlib
from typing import Any

import healpy as hp
import mpmath as mp
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import (
    FK4,
    AltAz,
    CartesianRepresentation,
    EarthLocation,
    SkyCoord,
)
from astropy.coordinates.erfa_astrom import erfa_astrom
from astropy.time import Time
from astropy.utils import iers

from radiosim.core.gaussian_morphology import icrs_tangent_axes_enu
from radiosim.core.iers import pinned_earth_orientation
from radiosim.core.polarization_transport import tangent_basis_angle

SITES = {
    "high_north": EarthLocation.from_geodetic(15.6 * u.deg, 78.2 * u.deg, 500 * u.m),
    "hera": EarthLocation.from_geodetic(
        21.4283 * u.deg, -30.72152 * u.deg, 1051.69 * u.m
    ),
}
EPOCHS = ("2025-01-01T00:00:00", "2025-07-01T13:21:00")
# Machine precision: nine float64 spacings at 1.
TOLERANCE = 2e-15
# The same at the deflection limiter, 1.4e-3 rad from the Sun's centre, where
# the map's derivative changes by 4e-2 over 1.4e-3 rad: one float64 spacing of
# the direction moves it by a few 1e-15.
SOLAR_TOLERANCE = 1e-14
# The pole of date is itself a computed direction, held to one float64 spacing at
# 1.  An error of that size in it turns the basis at a source a distance ``d``
# from the pole by up to ``POLE_ROUNDING / d``, 1e-13 rad for the ICRS pole in
# 2025; every other source keeps the bound above.
POLE_ROUNDING = 2.3e-16
# Far above any accuracy error and far below the error of a wrong row.
MASK_TOLERANCE = 1e-9

Vector = list[Any]


@pytest.fixture(autouse=True)
def offline_iers() -> Any:
    with iers.conf.set_temp("auto_download", False), mp.workdps(50):
        yield


def _dot(first: Vector, second: Vector) -> Any:
    return sum(a * b for a, b in zip(first, second, strict=True))


def _cross(a: Vector, b: Vector) -> Vector:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _unit(vector: Vector) -> Vector:
    length = mp.sqrt(_dot(vector, vector))
    return [x / length for x in vector]


def _matrix(rows: Any, vector: Vector) -> Vector:
    return [_dot(list(row), vector) for row in rows]


def _exact(values: Any) -> Any:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        return mp.mpf(float(array))
    return [_exact(value) for value in array]


class _ApparentMap:
    """ICRS unit vector to local East, North, Up, in 50-digit arithmetic."""

    def __init__(self, time: Time, location: Any) -> None:
        frame = AltAz(obstime=time, location=location, pressure=0 * u.hPa)
        astrom = erfa_astrom.get().apco(frame)
        for zero in ("refa", "refb", "diurab"):
            assert float(astrom[zero]) == 0.0
        for name in "eh em v bm1 bpn eral xpl ypl sphi cphi".split():
            setattr(self, name, _exact(astrom[name]))
        #: The Celestial Intermediate Pole in East, North, Up.  Aberration and
        #: light deflection move directions, not the axes of the frame.
        self.pole = self._topocentric([mp.mpf(0), mp.mpf(0), mp.mpf(1)])

    def __call__(self: Any, p: Vector) -> Vector:
        # Twice the Sun's gravitational radius in au, the ERFA constant.
        potential = mp.mpf(1.97412574336e-8) / self.em
        sun = self.eh
        separation = _dot(p, [a + b for a, b in zip(p, sun, strict=True)])
        weight = potential / max(separation, mp.mpf(1e-6))
        bend = _cross(p, _cross(sun, p))
        p = [a + weight * b for a, b in zip(p, bend, strict=True)]
        along = _dot(p, self.v)
        p = _unit(
            [
                a * self.bm1
                + (1 + along / (1 + self.bm1)) * b
                + potential * (b - along * a)
                for a, b in zip(p, self.v, strict=True)
            ]
        )
        return self._topocentric(_matrix(self.bpn, p))

    def _topocentric(self: Any, p: Vector) -> Vector:
        """Turn CIRS components into East, North, Up."""
        c, s = mp.cos(self.eral), mp.sin(self.eral)
        x, y, z = p[0] * c + p[1] * s, p[1] * c - p[0] * s, p[2]
        sx, cx = mp.sin(self.xpl), mp.cos(self.xpl)
        sy, cy = mp.sin(self.ypl), mp.cos(self.ypl)
        x, y, z = (
            cx * x + sx * z,
            sx * sy * x + cy * y - cx * sy * z,
            -sx * cy * x + sy * y + cx * cy * z,
        )
        return [y, self.cphi * z - self.sphi * x, self.cphi * x + self.sphi * z]

    def derivative(self, position: Vector, tangent: Vector) -> Vector:
        step = mp.mpf(10) ** -18

        def image(h: Any) -> Vector:
            return self(
                [
                    mp.cos(h) * a + mp.sin(h) * b
                    for a, b in zip(position, tangent, strict=True)
                ]
            )

        return [
            (a - b) / (2 * step) for a, b in zip(image(step), image(-step), strict=True)
        ]


def _basis(lon: float, lat: float) -> tuple[Vector, Vector, Vector]:
    lon_mp, lat_mp = mp.mpf(float(lon)), mp.mpf(float(lat))
    cl, sl = mp.cos(lon_mp), mp.sin(lon_mp)
    cb, sb = mp.cos(lat_mp), mp.sin(lat_mp)
    return [cb * cl, cb * sl, sb], [-sl, cl, mp.mpf(0)], [-sb * cl, -sb * sl, cb]


def _rotation_to_icrs(frame: str) -> Any:
    """Return Astropy's float64 matrix from ``frame`` to ICRS as exact rows."""
    if frame == "icrs":
        return _exact(np.eye(3))
    axes = SkyCoord(CartesianRepresentation(np.eye(3)), frame=frame)
    return _exact(axes.icrs.cartesian.xyz.value)


def _coordinates(frame: str, lon: np.ndarray, lat: np.ndarray) -> SkyCoord:
    return SkyCoord(lon * u.rad, lat * u.rad, frame=frame)


def _reference_angle(
    apparent: _ApparentMap, rows: Any, lon: float, lat: float, alt: float, az: float
) -> Any:
    """Return the catalogue basis's rotation into the operational basis.

    The basis is the exact tangent basis there of the celestial pole of date
    (the CIP) in East, North, Up: East along ``pole x r``.  The
    rotation is that of the map's polar decomposition, from the images of
    catalogue North and East (owner decision R2).
    """
    position, east, north = (_matrix(rows, vector) for vector in _basis(lon, lat))
    image = apparent.derivative(position, north)
    east_image = apparent.derivative(position, east)
    alt_mp, az_mp = mp.mpf(float(alt)), mp.mpf(float(az))
    centre = [
        mp.cos(alt_mp) * mp.sin(az_mp),
        mp.cos(alt_mp) * mp.cos(az_mp),
        mp.sin(alt_mp),
    ]
    operational_east = _unit(_cross(apparent.pole, centre))
    operational_north = _cross(centre, operational_east)
    a = _dot(image, operational_north)
    c = _dot(image, operational_east)
    b = _dot(east_image, operational_north)
    d = _dot(east_image, operational_east)
    return mp.atan2(c - b, a + d)


def _angle_errors(
    coordinates: SkyCoord,
    angles: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    time: Time,
    location: Any,
) -> np.ndarray:
    """Return each angle's error, less what the pole's rounding allows there."""
    apparent = _ApparentMap(time, location)
    rows = _rotation_to_icrs(coordinates.frame.name)
    horizontal = coordinates.transform_to(
        AltAz(obstime=time, location=location, pressure=0 * u.hPa)
    )
    pole = np.array([float(x) for x in apparent.pole])
    errors = []
    for angle, *direction in zip(
        angles, lon, lat, horizontal.alt.rad, horizontal.az.rad, strict=True
    ):
        error = mp.mpf(float(angle)) - _reference_angle(apparent, rows, *direction)
        alt, az = direction[2:]
        centre = [np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)]
        distance = float(np.linalg.norm(np.cross(pole, centre)))
        size = abs(float(mp.atan2(mp.sin(error), mp.cos(error))))
        errors.append(max(0.0, size - POLE_ROUNDING * (1.0 / distance - 1.0)))
    return np.array(errors)


def _sample() -> tuple[np.ndarray, np.ndarray]:
    """Return 24 directions over the sphere and 16 at or next to both poles."""
    rng = np.random.default_rng(58)
    colatitude = np.array([0.0, 5e-13, 2e-12, 1e-9, 1e-6, 1e-3, 0.0, 5e-13])
    lat = np.concatenate(
        (
            np.arcsin(rng.uniform(-1, 1, 24)),
            np.pi / 2 - colatitude,
            colatitude - np.pi / 2,
        )
    )
    return rng.uniform(0, 2 * np.pi, lat.size), lat


@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("site", sorted(SITES))
def test_reference_map_is_the_astropy_transform(site: str, epoch: str) -> None:
    """The oracle's positions are the public transform's, to rounding."""
    location, time = SITES[site], Time(epoch)
    lon, lat = _sample()
    apparent = _ApparentMap(time, location)
    expected = np.array(
        [
            [float(x) for x in apparent(_basis(*point)[0])]
            for point in zip(lon, lat, strict=True)
        ]
    )
    frame = AltAz(obstime=time, location=location, pressure=0 * u.hPa)
    north_east_up = _coordinates("icrs", lon, lat).transform_to(frame).cartesian.xyz
    actual = north_east_up.value.T[:, [1, 0, 2]]
    np.testing.assert_allclose(actual, expected, atol=3e-15, rtol=0)


@pytest.mark.parametrize("frame", ["icrs", "galactic", "fk5"])
@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("site", sorted(SITES))
def test_transport_angle_has_machine_precision(
    site: str, epoch: str, frame: str
) -> None:
    location, time = SITES[site], Time(epoch)
    lon, lat = _sample()
    coordinates = _coordinates(frame, lon, lat)
    angles = tangent_basis_angle(coordinates, time, location)
    errors = _angle_errors(coordinates, angles, lon, lat, time, location)
    np.testing.assert_array_less(errors, TOLERANCE)


@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("site", sorted(SITES))
def test_gaussian_axes_have_machine_precision(site: str, epoch: str) -> None:
    """Both axes, on the sphere and at both poles, where they used to vanish."""
    location, time = SITES[site], Time(epoch)
    lon, lat = _sample()
    actual = np.stack(icrs_tangent_axes_enu(lon, lat, time, location))
    apparent = _ApparentMap(time, location)
    errors = np.empty((2, lat.size))
    for row, point in enumerate(zip(lon, lat, strict=True)):
        position, east, north = _basis(*point)
        for axis, tangent in enumerate((east, north)):
            expected = apparent.derivative(position, tangent)
            errors[axis, row] = max(
                abs(float(mp.mpf(float(a)) - b))
                for a, b in zip(actual[axis, row], expected, strict=True)
            )
    np.testing.assert_array_less(errors, TOLERANCE)


# 0.05 deg lies inside the limiter, 0.0810 and 0.0811 deg on both sides of its
# edge (``1 + cos(angle to the anti-solar point) == 1e-6``).
@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("site", sorted(SITES))
@pytest.mark.parametrize("separation_deg", [0.05, 0.081, 0.0811, 0.3, 1.0, 10.0])
def test_axes_and_angle_next_to_the_sun(
    separation_deg: float, site: str, epoch: str
) -> None:
    """The deflection varies within arcminutes of the Sun's centre.

    The reference takes ERFA's Sun vector as ERFA holds it, unit only to
    rounding; next to the Sun that rounding is divided by ``1 + p.e``.
    """
    location, time = SITES[site], Time(epoch)
    apparent: Any = _ApparentMap(time, location)
    sun = -np.array([float(x) for x in apparent.eh])
    side = np.cross(sun, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, sun)
    turn = np.linspace(0.2, 6.2, 7)[:, None]
    theta = np.deg2rad(separation_deg)
    points = np.cos(theta) * sun + np.sin(theta) * (
        np.cos(turn) * side + np.sin(turn) * up
    )
    lon = np.arctan2(points[:, 1], points[:, 0])
    lat = np.arcsin(points[:, 2])
    coordinates = _coordinates("icrs", lon, lat)
    angles = tangent_basis_angle(coordinates, time, location)
    errors = _angle_errors(coordinates, angles, lon, lat, time, location)
    np.testing.assert_array_less(errors, SOLAR_TOLERANCE)
    actual = np.stack(icrs_tangent_axes_enu(lon, lat, time, location))
    for row, point in enumerate(zip(lon, lat, strict=True)):
        position, east, north = _basis(*point)
        for axis, tangent in enumerate((east, north)):
            expected = np.array(
                [float(x) for x in apparent.derivative(position, tangent)]
            )
            np.testing.assert_allclose(
                actual[axis, row], expected, atol=SOLAR_TOLERANCE, rtol=0
            )


@pytest.mark.parametrize("frame", ["icrs", "galactic"])
def test_mask_selects_pole_rows_too(frame: str) -> None:
    """A masked call keeps each kept row's own angle, at a pole or not.

    The tolerance tests the mask, not the accuracy: a row that is not its own
    is off by much more than 1e-9 rad, and the earlier finite differences
    (5e-12 rad at a pole) pass.
    """
    location, time = SITES["high_north"], Time(EPOCHS[0])
    lon, lat = _sample()
    # Keep rows on the sphere and at both poles, dropping some of each.
    mask = np.arange(lat.size) % 3 != 0
    assert np.any(mask & (np.abs(lat) == np.pi / 2))
    assert np.any(~mask & (np.abs(lat) == np.pi / 2))
    coordinates = _coordinates(frame, lon, lat)
    angles = tangent_basis_angle(coordinates, time, location, mask=mask)
    assert angles.shape == (np.count_nonzero(mask),)
    errors = _angle_errors(
        coordinates[mask], angles, lon[mask], lat[mask], time, location
    )
    np.testing.assert_array_less(errors, MASK_TOLERANCE)


def test_angle_keeps_the_shape_of_its_coordinates() -> None:
    location, time = SITES["hera"], Time(EPOCHS[0])
    lon, lat = (values[:36].reshape(4, 9) for values in _sample())
    coordinates = _coordinates("icrs", lon, lat)
    angles = tangent_basis_angle(coordinates, time, location)
    assert angles.shape == (4, 9)
    errors = _angle_errors(
        coordinates.reshape(-1),
        angles.ravel(),
        lon.ravel(),
        lat.ravel(),
        time,
        location,
    )
    np.testing.assert_array_less(errors, TOLERANCE)


def test_inputs_without_an_exact_transport_are_refused() -> None:
    location, time = SITES["hera"], Time(EPOCHS[0])
    lon, lat = _sample()
    fk4 = SkyCoord(lon * u.rad, lat * u.rad, frame=FK4())
    with pytest.raises(ValueError, match="fk4.*not a rotation"):
        tangent_basis_angle(fk4, time, location)
    icrs = _coordinates("icrs", lon, lat)
    times = Time(list(EPOCHS))
    with pytest.raises(ValueError, match="one (scalar )?time"):
        tangent_basis_angle(icrs[:2], times, location)
    with pytest.raises(ValueError, match="one (scalar )?time"):
        icrs_tangent_axes_enu(lon[:2], lat[:2], times, location)


def test_an_array_of_locations_is_refused() -> None:
    lon, lat = _sample()
    sites = EarthLocation.from_geodetic(
        [21.4283, 15.6] * u.deg, [-30.72152, 78.2] * u.deg, [1051.69, 500] * u.m
    )
    time = Time(EPOCHS[0])
    with pytest.raises(ValueError, match="one location"):
        icrs_tangent_axes_enu(lon[:2], lat[:2], time, sites)
    with pytest.raises(ValueError, match="one location"):
        tangent_basis_angle(_coordinates("icrs", lon[:2], lat[:2]), time, sites)


def test_one_coordinate_and_one_time_give_a_scalar() -> None:
    coordinate = SkyCoord(0.3 * u.rad, 0.2 * u.rad)
    angle = tangent_basis_angle(coordinate, Time([EPOCHS[0]]), SITES["hera"])
    assert np.shape(angle) == ()


POLAR_SITES = {
    "north_pole": EarthLocation.from_geodetic(0 * u.deg, 90 * u.deg, 0 * u.m),
    "south_pole": EarthLocation.from_geodetic(0 * u.deg, -90 * u.deg, 0 * u.m),
    "near_north_pole": EarthLocation.from_geodetic(10 * u.deg, 89.99 * u.deg, 0 * u.m),
}


@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("site", sorted(POLAR_SITES))
def test_transport_angle_at_a_site_next_to_a_geographic_pole(
    site: str, epoch: str
) -> None:
    """The celestial pole stands near the zenith; its neighbours take any azimuth."""
    location, time = POLAR_SITES[site], Time(epoch)
    pole = 1.0 if location.lat.deg > 0 else -1.0
    colatitude = np.repeat([0.0, 1e-6, 1e-4, 2.5e-3, 1e-2, 0.1], 8)
    lon = np.tile(np.linspace(0.1, 6.1, 8), 6)
    lat = pole * (np.pi / 2 - colatitude)
    coordinates = _coordinates("icrs", lon, lat)
    angles = tangent_basis_angle(coordinates, time, location)
    errors = _angle_errors(coordinates, angles, lon, lat, time, location)
    np.testing.assert_array_less(errors, TOLERANCE)


@pytest.mark.parametrize("site", sorted(SITES))
def test_a_time_array_of_length_one_is_one_time(site: str) -> None:
    """Angle and axes accept ``Time([t])`` as the one time ``t``."""
    location = SITES[site]
    lon, lat = _sample()
    coordinates = _coordinates("icrs", lon, lat)
    angles = tangent_basis_angle(coordinates, Time([EPOCHS[1]]), location)
    assert angles.shape == lon.shape
    errors = _angle_errors(coordinates, angles, lon, lat, Time(EPOCHS[1]), location)
    np.testing.assert_array_less(errors, TOLERANCE)
    actual = np.stack(icrs_tangent_axes_enu(lon, lat, Time([EPOCHS[1]]), location))
    apparent = _ApparentMap(Time(EPOCHS[1]), location)
    errors_axes = np.empty((2, lat.size))
    for row, point in enumerate(zip(lon, lat, strict=True)):
        position, east, north = _basis(*point)
        for axis, tangent in enumerate((east, north)):
            expected = apparent.derivative(position, tangent)
            errors_axes[axis, row] = max(
                abs(float(mp.mpf(float(a)) - b))
                for a, b in zip(actual[axis, row], expected, strict=True)
            )
    np.testing.assert_array_less(errors_axes, TOLERANCE)


def test_refracted_frame_is_refused() -> None:
    from radiosim.core.apparent_tangents import apparent_enu_tangents

    location, time = SITES["hera"], Time(EPOCHS[0])
    refracted = AltAz(obstime=time, location=location, pressure=1000 * u.hPa)
    with pytest.raises(ValueError, match="zero pressure"):
        apparent_enu_tangents(np.eye(3), (), refracted)


@pytest.mark.parametrize("pole", [1.0, -1.0], ids=["north", "south"])
def test_rime_gaussian_at_a_pole_has_its_shape(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, pole: float
) -> None:
    """A resolved Gaussian at a pole has the closed-form Gaussian envelope.

    The ratio to a point source at the same place is
    ``exp(-2 pi**2 (sa**2 ua**2 + sb**2 ub**2))``, with the baseline projected
    on the reference tangents along the major and minor axes.
    """
    from radiosim import Simulator
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky import create_from_arrays
    from radiosim.core.sky.operations import parallel
    from tests.fixtures.configs import valid_config_mapping

    ra, dec, pa_deg = 0.6, pole * np.pi / 2, 30.0
    major, minor = 60.0, 20.0
    frequencies = [100e6, 150e6]
    antennas = np.array([[0.0, 0, 0], [3000, 0, 0], [-500, 2000, 300]])

    def run(major_arcsec: float, minor_arcsec: float) -> Any:
        sky = create_from_arrays(
            np.array([ra]),
            np.array([dec]),
            np.ones(1),
            spectral_index=np.zeros(1),
            reference_frequency=100e6,
            precision=PrecisionConfig.double(),
            major_arcsec=np.array([major_arcsec]),
            minor_arcsec=np.array([minor_arcsec]),
            pa_deg=np.array([pa_deg]),
        )
        monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
        directory = tmp_path / f"run{major_arcsec}"
        directory.mkdir()
        mapping = valid_config_mapping(
            directory,
            visibility={"gaussian_source_model": "flat_envelope"},
            execution={
                "backend": "numpy",
                "sky_loading": {"executor": "thread", "max_workers": 1},
            },
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": frequencies,
                "channel_widths_hz": [1e6, 1e6],
            },
        )
        mapping["instrument"]["location"]["latitude_deg"] = 85.0 * pole
        pathlib.Path(mapping["instrument"]["source"]["path"]).write_text(
            "Name Number BeamID E N U Diameter\n"
            + "".join(
                f"ANT{i} {i} 0 {e} {n} {up} 14\n"
                for i, (e, n, up) in enumerate(antennas)
            )
        )
        simulator = Simulator.from_mapping(mapping, base_dir=directory)
        return simulator, simulator.run(progress=False)

    simulator, gaussian = run(major, minor)
    _, point = run(0.0, 0.0)
    # Parallel hands only: the source is unpolarized.
    ratio = np.abs(
        np.asarray(gaussian.visibilities)[..., [0, 3]]
        / np.asarray(point.visibilities)[..., [0, 3]]
    )
    sigmas = [
        mp.radians(mp.mpf(width) / 3600) / (2 * mp.sqrt(2 * mp.log(2)))
        for width in (major, minor)
    ]
    angle = mp.radians(mp.mpf(pa_deg))
    position, east, north = _basis(ra, dec)
    pairs = [(0, 1), (0, 2), (1, 2)]
    times = simulator.config.observation.time_grid.as_astropy()
    for time_index, time in enumerate(times):
        # The solver's own Earth-orientation table, not the ambient one.
        with pinned_earth_orientation():
            apparent = _ApparentMap(time, simulator._location)
        east_image = apparent.derivative(position, east)
        north_image = apparent.derivative(position, north)
        for channel, frequency in enumerate(frequencies):
            for first, second in pairs:
                uvw = [
                    mp.mpf(float(x)) * mp.mpf(frequency) / 299792458
                    for x in antennas[second] - antennas[first]
                ]
                along_east, along_north = _dot(uvw, east_image), _dot(uvw, north_image)
                along_major = along_east * mp.sin(angle) + along_north * mp.cos(angle)
                along_minor = along_east * mp.cos(angle) - along_north * mp.sin(angle)
                expected = float(
                    mp.exp(
                        -2
                        * mp.pi**2
                        * (
                            (sigmas[0] * along_major) ** 2
                            + (sigmas[1] * along_minor) ** 2
                        )
                    )
                )
                assert 0.05 < expected < 0.99
                row = _baseline_row(simulator, first, second)
                np.testing.assert_allclose(
                    ratio[time_index, row, channel], expected, rtol=1e-12
                )


def _baseline_row(simulator: Any, first: int, second: int) -> int:
    """Return the baseline row of an antenna pair."""
    pairs = [tuple(sorted((b.ant1.number, b.ant2.number))) for b in simulator.baselines]
    return pairs.index((first, second))


def test_galactic_map_pixels_next_to_the_pole_rotate_exactly() -> None:
    """HEALPix to point Q/U rotation in the rings closest to a Galactic pole."""
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky.operations.convert import healpix_map_to_point_arrays

    nside = 256
    npix = hp.nside2npix(nside)
    pixels = np.concatenate(
        (np.arange(24), [100_000, 400_000], npix - 24 + np.arange(24))
    )
    intensity = np.zeros(npix)
    intensity[pixels] = 1.0
    angle_in = 0.3
    precision = PrecisionConfig.double().with_overrides(
        sky_model={
            "flux": "float64",
            "spectral_index": "float64",
            "healpix_maps": "float64",
        }
    )
    arrays = healpix_map_to_point_arrays(
        intensity,
        100e6,
        "rayleigh-jeans",
        healpix_q_maps=(intensity * np.cos(2 * angle_in))[None, :],
        healpix_u_maps=(intensity * np.sin(2 * angle_in))[None, :],
        observation_frequencies=np.array([100e6]),
        freq_index=0,
        healpix_maps=intensity[None, :],
        coordinate_frame="galactic",
        precision=precision,
        warn=False,
    )
    rows = _rotation_to_icrs("galactic")
    theta, phi = hp.pix2ang(nside, np.sort(pixels))
    flux = np.asarray(arrays["flux"])
    for k in range(pixels.size):
        _, _, north = _basis(phi[k], np.pi / 2 - theta[k])
        galactic_north = _matrix(rows, north)
        _, icrs_east, icrs_north = _basis(arrays["ra_rad"][k], arrays["dec_rad"][k])
        turn = mp.atan2(
            _dot(galactic_north, icrs_east), _dot(galactic_north, icrs_north)
        )
        expected = mp.mpf(float(flux[k])) * mp.expj(2 * (mp.mpf(angle_in) + turn))
        actual = mp.mpc(float(arrays["stokes_q"][k]), float(arrays["stokes_u"][k]))
        assert float(abs(actual - expected) / flux[k]) < TOLERANCE
