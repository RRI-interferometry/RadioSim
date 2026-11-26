"""Q/U transport angle for a source at, or within ``offset_by``'s reach of, a pole.

Convention.  At an exact coordinate pole the supplied longitude still defines
the tangent basis: catalogue North is the direction of increasing latitude
along that meridian, ``(-sin(lat) cos(lon), -sin(lat) sin(lon), cos(lat))``.
The transport angle there is the limit of the angle along that meridian.

Oracle.  The expected angle is built here without ``directional_offset_by``
and without the code under test: the source is pushed through the public
pressure-zero Astropy transform at explicit Cartesian points
``cos(h) r + sin(h) n`` on its own meridian, the central differences are
Richardson-extrapolated to sixth order, and the image is projected onto the
operational North/East basis written from the observer's celestial pole
``(alt, az) = (latitude, 0)``.
"""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import (
    AltAz,
    CartesianRepresentation,
    EarthLocation,
    SkyCoord,
    UnitSphericalRepresentation,
)
from astropy.time import Time
from astropy.utils import iers

from radiosim.core.polarization_transport import tangent_basis_angle

SITES = {
    "high_north": EarthLocation.from_geodetic(15.6 * u.deg, 78.2 * u.deg, 500 * u.m),
    "hera": EarthLocation.from_geodetic(21.4283 * u.deg, -30.72152 * u.deg, 1073 * u.m),
}
EPOCHS = ("2025-01-01T00:00:00", "2025-07-01T13:21:00")
LONGITUDES = np.array([0.0, 0.3, 1.0, 2.0, 3.0, np.pi, 4.4, 6.0])


def _coordinates(frame: str, lon: np.ndarray, lat: np.ndarray) -> SkyCoord:
    if frame == "galactic":
        return SkyCoord(l=lon * u.rad, b=lat * u.rad, frame="galactic")
    return SkyCoord(ra=lon * u.rad, dec=lat * u.rad, frame=frame)


def _oracle_angle(
    frame: str, lon: np.ndarray, lat: np.ndarray, time: Time, location: Any
) -> np.ndarray:
    horizontal = AltAz(obstime=time, location=location, pressure=0 * u.hPa)
    position = np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=1
    )
    north = np.stack(
        (-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=1
    )

    def image(step: float) -> np.ndarray:
        vector = np.cos(step) * position + np.sin(step) * north
        spherical = CartesianRepresentation(vector.T).represent_as(
            UnitSphericalRepresentation
        )
        coordinates = SkyCoord(spherical, frame=frame)
        return coordinates.transform_to(horizontal).cartesian.xyz.value.T

    steps = (2.0**-9, 2.0**-10, 2.0**-11)
    central = [(image(h) - image(-h)) / (2 * np.sin(h)) for h in steps]
    fourth = [(4 * central[1] - central[0]) / 3, (4 * central[2] - central[1]) / 3]
    derivative = (16 * fourth[1] - fourth[0]) / 15
    centre = image(0.0)
    latitude = location.lat.rad
    pole = np.array([np.cos(latitude), 0.0, np.sin(latitude)])
    operational_north = pole - (centre @ pole)[:, None] * centre
    operational_north /= np.linalg.norm(operational_north, axis=1)[:, None]
    # AltAz Cartesian axes are (North, East, Up), so East = centre x North.
    operational_east = np.cross(centre, operational_north)
    return np.arctan2(
        np.sum(derivative * operational_east, axis=1),
        np.sum(derivative * operational_north, axis=1),
    )


def _wrapped(angle: np.ndarray) -> np.ndarray:
    return np.abs(np.angle(np.exp(1j * angle)))


@pytest.mark.parametrize("frame", ["icrs", "galactic"])
@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("site", sorted(SITES))
def test_exact_pole_angle_follows_the_supplied_meridian(
    site: str, epoch: str, frame: str
) -> None:
    """At an exact pole the longitude names the basis; the angle is not 0."""
    location, time = SITES[site], Time(epoch)
    lon = np.concatenate((LONGITUDES, LONGITUDES))
    lat = np.concatenate(
        (np.full(LONGITUDES.size, np.pi / 2), np.full(LONGITUDES.size, -np.pi / 2))
    )
    with iers.conf.set_temp("auto_download", False):
        actual = tangent_basis_angle(_coordinates(frame, lon, lat), time, location)
        expected = _oracle_angle(frame, lon, lat, time, location)
    assert actual.dtype == np.float64
    assert actual.shape == lon.shape
    np.testing.assert_array_less(_wrapped(actual - expected), 1e-11)


@pytest.mark.parametrize("epoch", EPOCHS)
@pytest.mark.parametrize("site", sorted(SITES))
@pytest.mark.parametrize("pole", [1.0, -1.0], ids=["north", "south"])
def test_angle_is_continuous_along_the_meridian_into_the_pole(
    pole: float, site: str, epoch: str
) -> None:
    """No jump where ``offset_by``'s pole branch (``cos(lat) < 1e-12``) starts.

    The dense colatitudes straddle that boundary; the angle is linear in
    colatitude there to rounding, and it matches the oracle out to 1e-3 rad.
    """
    location, time = SITES[site], Time(epoch)
    dense = np.linspace(0.0, 2e-12, 201)
    colatitude = np.concatenate((dense, np.logspace(-11, -3, 9)))
    for lon_value in (0.4, 2.5, 5.1):
        lat = pole * (np.pi / 2 - colatitude)
        lon = np.full_like(lat, lon_value)
        with iers.conf.set_temp("auto_download", False):
            actual = tangent_basis_angle(_coordinates("icrs", lon, lat), time, location)
            expected = _oracle_angle("icrs", lon, lat, time, location)
        np.testing.assert_array_less(_wrapped(actual - expected), 1e-11)
        inside = np.cos(lat[: dense.size]) < 1e-12
        assert inside.any() and not inside.all()
        unwrapped = np.unwrap(actual[: dense.size])
        design = np.vstack((np.ones(dense.size), dense)).T
        coefficients, *_ = np.linalg.lstsq(design, unwrapped, rcond=None)
        np.testing.assert_array_less(np.abs(unwrapped - design @ coefficients), 1e-11)


def test_offset_by_pole_branch_is_the_one_the_angle_replaces() -> None:
    """Pin the Astropy behaviour behind the fix.

    Inside ``offset_by``'s pole branch, offsets of ``+step`` and ``-step``
    along position angle 0 land on one meridian, so their difference has no
    component along catalogue North. Just outside it they land on opposite
    meridians, as they should.
    """
    step = 2.0**-12 * u.rad
    lon = 0.7
    for colatitude, same_meridian in ((0.0, True), (5e-13, True), (2e-12, False)):
        for pole in (1.0, -1.0):
            source = SkyCoord(
                ra=lon * u.rad, dec=pole * (np.pi / 2 - colatitude) * u.rad
            )
            plus = source.directional_offset_by(0 * u.rad, step)
            minus = source.directional_offset_by(0 * u.rad, -step)
            separation = np.angle(np.exp(1j * (plus.ra.rad - minus.ra.rad)))
            assert np.isclose(abs(separation), 0.0 if same_meridian else np.pi)


@pytest.mark.parametrize("pole", [1.0, -1.0], ids=["north", "south"])
@pytest.mark.parametrize("basis", ["linear", "circular"])
def test_rime_pole_source_matches_its_meridian_limit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, basis: str, pole: float
) -> None:
    """A fully polarized point source exactly at a pole, end to end.

    Its visibilities are the limit of the same source at colatitude ``eps``
    on the same RA, and moving the pole source to another RA is a spin-two
    basis rotation by twice the RA difference. The non-conformal part of the
    ICRS-to-AltAz map (about 7e-9 rad of skew between the North and East
    images, here and away from the pole) bounds how exactly the latter holds.
    """
    from radiosim import Simulator
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky import create_from_arrays
    from radiosim.core.sky.operations import parallel
    from tests.fixtures.configs import valid_config_mapping

    stokes_i, stokes_q, stokes_u, stokes_v = 5.0, 1.2, -0.8, 0.3
    linear_flux = np.hypot(stokes_q, stokes_u)

    def run(ra: float, dec: float, q: float, u_stokes: float) -> np.ndarray:
        sky = create_from_arrays(
            ra_rad=np.array([ra]),
            dec_rad=np.array([dec]),
            flux=np.array([stokes_i]),
            spectral_index=np.zeros(1),
            stokes_q=np.array([q]),
            stokes_u=np.array([u_stokes]),
            stokes_v=np.array([stokes_v]),
            reference_frequency=100e6,
            precision=PrecisionConfig.standard(),
        )
        monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
        directory = tmp_path / f"run{len(list(tmp_path.iterdir()))}"
        directory.mkdir()
        mapping = valid_config_mapping(
            directory,
            execution={
                "backend": "numpy",
                "sky_loading": {"executor": "thread", "max_workers": 1},
            },
            frequency={
                "mode": "explicit",
                "channel_frequencies_hz": [100e6, 150e6],
                "channel_widths_hz": [1e6, 1e6],
            },
            obs_time={
                "start_time": "2025-01-01T00:00:00",
                "duration_seconds": 14400.0,
                "time_step_seconds": 7200.0,
            },
            receptors={
                "default": {"basis": basis, "feed_rotation_deg": 0.0},
                "overrides": [],
                "output_basis": "auto",
            },
        )
        # The pole stands 85 degrees high, close to the analytic beam's axis.
        mapping["instrument"]["location"]["latitude_deg"] = 85.0 * pole
        simulator = Simulator.from_mapping(mapping, base_dir=directory)
        with iers.conf.set_temp("auto_download", False):
            return np.asarray(simulator.run(progress=False).visibilities)

    first_ra, second_ra = 0.6, 2.9
    at_pole = run(first_ra, pole * np.pi / 2, stokes_q, stokes_u)
    assert np.abs(at_pole).max() > 1.0
    for eps in (1e-7, 1e-9):
        near = run(first_ra, pole * (np.pi / 2 - eps), stokes_q, stokes_u)
        assert np.abs(near - at_pole).max() <= 2e3 * eps * linear_flux

    moved = run(second_ra, pole * np.pi / 2, stokes_q, stokes_u)
    rotated = (stokes_q + 1j * stokes_u) * np.exp(-2j * pole * (second_ra - first_ra))
    same_sky = run(first_ra, pole * np.pi / 2, rotated.real, rotated.imag)
    assert np.abs(moved - same_sky).max() <= 1e-7 * linear_flux
    assert np.abs(moved - at_pole).max() > 0.1 * linear_flux
