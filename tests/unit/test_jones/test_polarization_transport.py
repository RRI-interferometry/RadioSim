"""Independent spherical-position-angle oracle for direct tangent transport."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from radiosim.core.polarization_transport import (
    tangent_basis_angle,
    transport_linear_stokes,
)
from tests.support.celestial_pole import celestial_pole_enu


def _operational(coords, frame):
    # Hour angle and declination about the pole of date, the altitude and
    # azimuth of which take the place of the latitude and due North.
    east, north, up = celestial_pole_enu(frame.obstime, frame.location)
    latitude = np.arctan2(up, np.hypot(east, north))
    horizontal = coords.transform_to(frame)
    a, z = horizontal.alt.rad, horizontal.az.rad - np.arctan2(east, north)
    dec = np.arcsin(
        np.sin(latitude) * np.sin(a) + np.cos(latitude) * np.cos(a) * np.cos(z)
    )
    hour = np.arctan2(
        -np.cos(a) * np.sin(z),
        np.cos(latitude) * np.sin(a) - np.sin(latitude) * np.cos(a) * np.cos(z),
    )
    return SkyCoord(ra=-hour * u.rad, dec=dec * u.rad, frame="icrs")


def _unit(coords):
    ra, dec = coords.ra.rad, coords.dec.rad
    return np.stack(
        (np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)), -1
    )


def _rotation_oracle(coords, frame, step=1e-5):
    """The rotation part of the catalogue-to-operational tangent map.

    Central differences of the operational positions of offsets along
    catalogue North (position angle 0) and East (pi/2) give the images of both
    basis vectors; the angle is ``atan2(c - b, a + d)`` of that 2x2 map in the
    operational North/East pair (owner decision R2: the physical rotation of
    the basis, not the image of North alone).
    """
    center = _operational(coords, frame)
    ra, dec = center.ra.rad, center.dec.rad
    north = np.stack(
        (-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)), -1
    )
    east = np.stack((-np.sin(ra), np.cos(ra), np.zeros_like(ra)), -1)
    images = []
    for angle in (0.0, np.pi / 2):
        plus = _operational(
            coords.directional_offset_by(angle * u.rad, step * u.rad), frame
        )
        minus = _operational(
            coords.directional_offset_by(angle * u.rad, -step * u.rad), frame
        )
        images.append((_unit(plus) - _unit(minus)) / (2 * step))
    north_image, east_image = images
    a = np.sum(north_image * north, -1)
    c = np.sum(north_image * east, -1)
    b = np.sum(east_image * north, -1)
    d = np.sum(east_image * east, -1)
    return np.arctan2(c - b, a + d)


@pytest.mark.parametrize("latitude", [-30.72152, 42.0])
@pytest.mark.parametrize(
    "time", ["2025-01-01T00:00:00", "2025-01-01T04:00:00", "2025-07-01T12:00:00"]
)
def test_transport_matches_independent_spherical_oracle(latitude, time):
    coordinates = SkyCoord(
        ra=[20, 25, 15, 120, 280] * u.deg, dec=[-30.72, -26, -35, 60, -70] * u.deg
    )
    location = EarthLocation.from_geodetic(
        21.4283 * u.deg, latitude * u.deg, 1051.69 * u.m
    )
    frame = AltAz(obstime=Time(time), location=location, pressure=0 * u.hPa)
    with iers.conf.set_temp("auto_download", False):
        expected = _rotation_oracle(coordinates, frame)
        actual = tangent_basis_angle(coordinates, Time(time), location)
    np.testing.assert_allclose(actual, expected, atol=3e-10, rtol=0)
    q, uu = np.array([1, 0.2, -0.3, 0.5, 0.7]), np.array([0.4, -0.1, 0.2, -0.2, 0.3])
    qr, ur = transport_linear_stokes(q, uu, actual, xp=np)
    np.testing.assert_allclose(
        qr + 1j * ur, (q + 1j * uu) * np.exp(2j * expected), atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(qr**2 + ur**2, q**2 + uu**2, atol=1e-15)


@pytest.mark.parametrize(
    "representation",
    ["point_sources", "point_rm", "point_sampled", "healpix_map", "healpix_galactic"],
)
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_public_direct_solver_transports_each_source_before_summing(
    tmp_path, monkeypatch, representation, backend
):
    from radiosim import Simulator
    from radiosim.core.beam import BeamSystem
    from radiosim.core.precision import PrecisionConfig
    from radiosim.core.sky import HealpixData, SkyModel, create_from_arrays
    from radiosim.core.sky.operations import parallel
    from tests.fixtures.configs import (
        backend_execution,
        valid_config_mapping,
        visibility_section,
    )

    if representation.startswith("point"):
        sky = create_from_arrays(
            ra_rad=np.deg2rad([20.0, 25.0, 15.0]),
            dec_rad=np.deg2rad([-30.72, -26.0, -35.0]),
            flux=np.array([3.0, 2.0, 4.0]),
            spectral_index=np.zeros(3),
            stokes_q=np.array([0.6, -0.3, 0.2]),
            stokes_u=np.array([-0.4, 0.5, 0.1]),
            stokes_v=np.array([0.2, -0.1, 0.3]),
            reference_frequency=100e6,
            precision=PrecisionConfig.double(),
        )
        coordinates = SkyCoord(
            ra=sky.point.ra_rad * u.rad, dec=sky.point.dec_rad * u.rad
        )
        values = np.stack(
            (sky.point.flux, sky.point.stokes_q, sky.point.stokes_u, sky.point.stokes_v)
        )
        if representation == "point_rm":
            from dataclasses import replace

            from radiosim.core.sky.containers import PointPolarization

            reference = np.array([90e6, 110e6, 95e6])
            alpha = np.array([-0.7, 0.3, 0.1])
            rm = np.array([1.0, -0.3, 0.0])
            sky = sky.replace(
                point=replace(
                    sky.point,
                    ref_freq=reference,
                    spectral_index=alpha,
                    polarization=PointPolarization(rotation_measure=rm),
                )
            )
            scale = (100e6 / reference) ** alpha
            linear = (
                (values[1] + 1j * values[2])
                * scale
                * np.exp(2j * rm * 299792458.0**2 * ((100e6) ** -2 - reference**-2))
            )
            values = np.stack(
                (values[0] * scale, linear.real, linear.imag, values[3] * scale)
            )
        elif representation == "point_sampled":
            from dataclasses import replace

            from radiosim.core.sky.containers import PointSpectrum

            values = np.array(
                [[4.0, 3.0, 2.0], [0.3, 0.2, -0.1], [-0.2, 0.4, 0.3], [0.1, 0.2, 0.3]]
            )
            sky = sky.replace(
                point=replace(
                    sky.point,
                    spectrum=PointSpectrum(
                        frequencies=np.array([100e6]),
                        flux=values[0][None, :],
                        stokes_q=values[1][None, :],
                        stokes_u=values[2][None, :],
                        stokes_v=values[3][None, :],
                    ),
                )
            )
    else:
        from astropy.constants import c, k_B

        sky = SkyModel(
            healpix=HealpixData(
                coordinate_frame=(
                    "galactic" if representation == "healpix_galactic" else "icrs"
                ),
                maps=np.full((1, 12), 3.0),
                q_maps=np.linspace(-0.5, 0.5, 12)[None, :],
                u_maps=np.full((1, 12), 0.2),
                v_maps=np.full((1, 12), 0.1),
                nside=1,
                frequencies=np.array([100e6]),
            ),
            precision=PrecisionConfig.double(),
            brightness_conversion="rayleigh-jeans",
        )
        coordinates = sky.healpix.pixel_coords
        factor = 2 * k_B.value * (100e6 / c.value) ** 2 * 1e26 * (4 * np.pi / 12)
        values = (
            np.stack(
                (
                    sky.healpix.maps[0],
                    sky.healpix.q_maps[0],
                    sky.healpix.u_maps[0],
                    sky.healpix.v_maps[0],
                )
            )
            * factor
        )
    monkeypatch.setattr(parallel, "_run_one_loader", lambda *args: sky)
    monkeypatch.setattr(
        BeamSystem,
        "evaluate_jones",
        lambda self, antenna, **kw: np.broadcast_to(
            np.eye(2), (len(kw["altitude_rad"]), 2, 2)
        ),
    )
    mapping = valid_config_mapping(
        tmp_path,
        execution={
            **backend_execution(backend),
            "sky_loading": {"executor": "thread", "max_workers": 1},
        },
        frequency={
            "mode": "explicit",
            "channel_frequencies_hz": [100e6],
            "channel_widths_hz": [1e6],
        },
        obs_time={
            "start_time": "2025-01-01T00:00:00",
            "duration_seconds": 7200.0,
            "time_step_seconds": 2400.0,
            "exposure_rule": "full_cadence",
        },
        visibility=visibility_section(
            "point_sources" if representation.startswith("point") else "healpix_map"
        ),
        baseline_selection={"correlations": "auto"},
    )
    if not representation.startswith("point"):
        mapping["sky_model"]["sources"][0]["nside"] = 1
    # A rime run whose result the receptor frame can change names it; ``celestial``
    # is the frame these values were pinned under.
    mapping.setdefault("receptors", {})["frame"] = "celestial"
    simulator = Simulator.from_mapping(mapping, base_dir=tmp_path)
    with iers.conf.set_temp("auto_download", False):
        result = simulator.run(progress=False)
        for index, time in enumerate(
            simulator.config.observation.time_grid.as_astropy()
        ):
            frame = AltAz(
                obstime=time, location=simulator._location, pressure=0 * u.hPa
            )
            visible = coordinates.transform_to(frame).alt.rad > 0
            current = coordinates[visible]
            angle = _rotation_oracle(current, frame)
            intensity, qv, uv, vv = values[:, visible]
            linear = (qv + 1j * uv) * np.exp(2j * angle)
            ii, qq, uu, vv = map(np.sum, (intensity, linear.real, linear.imag, vv))
            expected = 0.5 * np.array([ii - qq, uu - 1j * vv, uu + 1j * vv, ii + qq])
            np.testing.assert_allclose(
                result.visibilities[index, :, 0, :],
                np.broadcast_to(expected, (2, 4)),
                rtol=5e-10,
                atol=1e-9,
            )
